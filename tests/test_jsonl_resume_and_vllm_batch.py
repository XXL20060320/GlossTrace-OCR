from __future__ import annotations

import hashlib
import io
import json
import os
import stat
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from examples import vllm_batch
from examples.vllm_batch import load_and_normalize_page, run_vllm_batch
from glosstrace_ocr import cli
from glosstrace_ocr.image_io import normalize_ancient_image
from glosstrace_ocr.jsonl_io import (
    build_page_record,
    normalize_layout_model_fingerprint,
    normalize_model_fingerprint,
    pil_image_sha256,
    prepare_resume_jsonl,
)


class Reader:
    device_label = "cpu"
    device_str = "cpu"
    load_sec = load_vram_gb = 0

    def __init__(self, model_path_or_id: str | None, device: str, hub: str):
        self.model_spec = model_path_or_id
        self.resolved_source = None
        self.hub = hub
        self.calls = []
        self.loaded = False
        self.degraded = False

    def ensure_loaded(self) -> None:
        self.loaded = True

    def recognize(
        self, path: Path, simplified: bool, return_char_details: bool
    ) -> dict:
        self.calls.append(path.name)
        value = normalize_ancient_image(path).getpixel((0, 0))[0]
        diplomatic = f"頁{value}"
        text = diplomatic.replace("頁", "页") if simplified else diplomatic
        result = {
            "text": text,
            "diplomatic_text": diplomatic,
            "stats": {
                "eos": not self.degraded or value != 1,
                "rescued_non_eos": self.degraded,
            },
        }
        if simplified:
            result["simplified_text"] = text
        if return_char_details:
            result["chars"] = [
                {"ch": c} for c in ("錯" if self.degraded else diplomatic)
            ]
        return result


class TestBatch(TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "out" / "book.jsonl"
        self.paths = [self.root / name for name in ("1.png", "2.jpg", "3.png")]
        for path in self.paths:
            self.save(path)
        self.addCleanup(setattr, cli, "GlossTraceOCR", cli.GlossTraceOCR)
        self.addCleanup(
            setattr, cli, "GlossTraceLayoutDetector", cli.GlossTraceLayoutDetector
        )
        cli.GlossTraceOCR = self.new_reader
        self.degraded = False

    def new_reader(self, **kwargs: str) -> Reader:
        self.reader = Reader(**kwargs)
        self.reader.degraded = self.degraded
        return self.reader

    def save(self, path: Path) -> None:
        Image.new("RGB", (4, 6), (int(path.stem),) * 3).save(path)

    def read(self) -> list[dict]:
        return [json.loads(line) for line in self.out.read_bytes().splitlines()]

    def batch(self, *flags: str) -> int:
        return cli.main(
            [str(self.root), "--format", "jsonl", "--out", str(self.out), *flags]
        )

    def test_error_then_repair(self) -> None:
        self.paths[1].write_bytes(b"broken")
        self.assertEqual(self.batch(), 1)
        rows = self.read()
        self.assertEqual([r["status"] for r in rows], ["ok", "error", "ok"])
        self.assertTrue(rows[1]["error"].startswith("ValueError:"))
        self.assertTrue(rows[0]["chars_aligned"])
        self.save(self.paths[1])
        self.assertEqual(self.batch("--resume"), 0)
        self.assertEqual(self.reader.calls, ["2.jpg"])
        self.assertEqual(
            sorted(r["source"] for r in self.read()), ["1.png", "2.jpg", "3.png"]
        )
        self.assertTrue(all(r["status"] == "ok" for r in self.read()))

    def test_non_resume_overwrites_instead_of_appending(self) -> None:
        self.assertEqual(self.batch(), 0)
        self.assertEqual(len(self.read()), 3)
        self.assertEqual(self.batch(), 0)
        self.assertEqual(len(self.read()), 3)

        # Residual truncated half-line from a prior crash is cleanly overwritten
        self.out.write_bytes(self.out.read_bytes() + b'{"text":"\xe9')
        self.assertEqual(self.batch(), 0)
        rows = self.read()
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(r["status"] == "ok" for r in rows))

        # Same overwrite guarantee for vLLM batch writer
        def generate(prompts: list) -> list:
            result = SimpleNamespace(text="甲", finish_reason="stop")
            return [SimpleNamespace(outputs=[result]) for _ in prompts]

        args = (self.paths, generate, self.out, "m", "OCR:", 100, 2)
        self.assertEqual(run_vllm_batch(*args, False, self.root), 0)
        self.assertEqual(len(self.read()), 3)
        self.out.write_bytes(self.out.read_bytes() + b'{"partial":')
        self.assertEqual(run_vllm_batch(*args, False, self.root), 0)
        self.assertEqual(len(self.read()), 3)

    def test_simplified_chars_aligned_and_dual_text(self) -> None:
        self.assertEqual(self.batch("--simplified"), 0)
        rows = self.read()
        self.assertEqual(len(rows), 3)
        for idx, row in enumerate(rows, 1):
            self.assertEqual(row["text"], f"页{idx}")
            self.assertEqual(row["diplomatic_text"], f"頁{idx}")
            self.assertEqual(row["simplified_text"], f"页{idx}")
            self.assertTrue(row["chars_aligned"])

        direct = build_page_record(
            source="1.png",
            sha256="abc",
            backend="transformers",
            model="m",
            params={"simplified": True},
            text="页1",
            diplomatic_text="頁1",
            simplified_text="页1",
            chars=[{"ch": "頁"}, {"ch": "1"}],
        )
        self.assertTrue(direct["chars_aligned"])
        self.assertEqual(direct["diplomatic_text"], "頁1")
        self.assertEqual(direct["simplified_text"], "页1")

    def test_model_fingerprint_normalization(self) -> None:
        model_dir = self.root / "local_model"
        model_dir.mkdir()
        orig_cwd = Path.cwd()
        try:
            os.chdir(self.root.parent)
            rel_model = os.path.relpath(model_dir, Path.cwd())
            abs_model = str(model_dir.resolve())
            self.assertEqual(
                normalize_model_fingerprint(rel_model),
                normalize_model_fingerprint(abs_model),
            )
            self.assertNotEqual(
                normalize_model_fingerprint(None, hub="modelscope"),
                normalize_model_fingerprint(None, hub="huggingface"),
            )
            with mock.patch.dict(os.environ, {"GLOSSTRACE_MODEL_ID": "org/model-a"}, clear=False):
                fp_a = normalize_model_fingerprint(None, hub="auto")
            with mock.patch.dict(os.environ, {"GLOSSTRACE_MODEL_ID": "org/model-b"}, clear=False):
                fp_b = normalize_model_fingerprint(None, hub="auto")
            self.assertNotEqual(fp_a, fp_b)

            with mock.patch.dict(os.environ, {"GLOSSTRACE_MODEL_DIR": abs_model}, clear=False):
                fp_env = normalize_model_fingerprint(None, hub="auto")
            self.assertEqual(fp_env, abs_model)

            # CLI resume matches across relative and absolute local model paths
            self.assertEqual(self.batch("--model", rel_model), 0)
            self.assertEqual(len(self.reader.calls), 3)
            self.assertEqual(self.batch("--resume", "--model", abs_model), 0)
            self.assertEqual(self.reader.calls, [])

            # vLLM resume matches across relative and absolute local model paths
            calls = 0

            def generate(prompts: list) -> list:
                nonlocal calls
                calls += len(prompts)
                result = SimpleNamespace(text="甲", finish_reason="stop")
                return [SimpleNamespace(outputs=[result]) for _ in prompts]

            vllm_out = self.root / "out" / "vllm.jsonl"
            self.assertEqual(
                run_vllm_batch(self.paths, generate, vllm_out, rel_model, "OCR:", 64, 2, False, self.root),
                0,
            )
            self.assertEqual(calls, 3)
            calls = 0
            self.assertEqual(
                run_vllm_batch(self.paths, generate, vllm_out, abs_model, "OCR:", 64, 2, True, self.root),
                0,
            )
            self.assertEqual(calls, 0)
        finally:
            os.chdir(orig_cwd)

    def test_interrupted_and_complete(self) -> None:
        first = self.paths[0]
        self.out.parent.mkdir()
        record = {
            "schema": "glosstrace.page/1",
            "source": first.name,
            "sha256": hashlib.sha256(first.read_bytes()).hexdigest(),
            "backend": "transformers",
            "model": normalize_model_fingerprint(None, hub="auto"),
            "params": {"simplified": False, "return_char_details": True, "layout": False},
            "text": "頁1",
            "native_lines": [],
            "status": "ok",
            "error": None,
            "stats": {"eos": True, "rescued_non_eos": False},
        }
        self.out.write_bytes(json.dumps(record).encode() + b'\n{"text":"\xe9')
        self.assertEqual(self.batch("--resume"), 0)
        self.assertEqual(self.reader.calls, ["2.jpg", "3.png"])
        self.assertEqual([r["source"] for r in self.read()], [p.name for p in self.paths])
        before = self.out.read_bytes()
        self.assertEqual(self.batch("--resume"), 0)
        self.assertFalse(self.reader.loaded)
        self.assertEqual(self.reader.calls, [])
        self.assertEqual(self.out.read_bytes(), before)
        self.out.write_bytes(before.rstrip())
        self.save(self.root / "4.png")
        self.assertEqual(self.batch("--resume"), 0)
        self.assertEqual(len(self.read()), 4)

    def test_middle_corruption_and_non_dict_and_permissions(self) -> None:
        self.out.parent.mkdir()
        data = b"{}\n{\n{}\n"
        self.out.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "第 2 行"):
            prepare_resume_jsonl(self.out, "transformers", "default:auto", {})
        self.assertEqual(self.out.read_bytes(), data)

        # CLI catches ValueError and exits with code 2
        err = io.StringIO()
        with redirect_stderr(err):
            code = self.batch("--resume")
        self.assertEqual(code, 2)
        self.assertIn("[错误]", err.getvalue())

        # Non-dict JSON in middle raises ValueError
        for bad_line in (b"null\n", b"123\n", b"[]\n"):
            self.out.write_bytes(b"{}\n" + bad_line + b"{}\n")
            with self.assertRaisesRegex(ValueError, "第 2 行"):
                prepare_resume_jsonl(self.out, "transformers", "default:auto", {})

        # Corrupt trailing line WITH newline raises ValueError (not silently dropped)
        for bad_tail in (b"{}\n{corrupt}\n", b"{}\nnull\n"):
            self.out.write_bytes(bad_tail)
            with self.assertRaisesRegex(ValueError, "第 2 行"):
                prepare_resume_jsonl(self.out, "transformers", "default:auto", {})

        # Non-dict truncated trailing line WITHOUT newline is discarded & permissions preserved
        self.out.write_bytes(b"{}\n123")
        os.chmod(self.out, 0o644)
        prepare_resume_jsonl(self.out, "transformers", "default:auto", {})
        self.assertEqual(self.out.read_bytes(), b"{}\n")
        if os.name != "nt":
            self.assertEqual(stat.S_IMODE(self.out.stat().st_mode), 0o644)

    def test_fingerprints(self) -> None:
        self.assertEqual(self.batch(), 0)
        for flags in (["--simplified"], ["--simplified", "--model", "another"]):
            self.assertEqual(self.batch("--resume", *flags), 0)
            self.assertEqual(len(self.reader.calls), 3)
        Image.new("RGB", (2, 2)).save(self.paths[0])
        self.assertEqual(self.batch("--resume", *flags), 0)
        self.assertEqual(self.reader.calls, ["1.png"])

    def test_pil_image_sha256_includes_mode_and_size(self) -> None:
        im_a = Image.new("RGB", (2, 4), (255, 255, 255))
        im_b = Image.new("RGB", (4, 2), (255, 255, 255))
        self.assertEqual(im_a.tobytes(), im_b.tobytes())
        self.assertNotEqual(pil_image_sha256(im_a), pil_image_sha256(im_b))

    def test_degraded_stdout(self) -> None:
        self.degraded = True
        err, out = io.StringIO(), io.StringIO()
        with redirect_stderr(err), redirect_stdout(out):
            self.assertEqual(cli.main([str(self.root), "--format", "jsonl"]), 0)
        rows = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual([r["status"] for r in rows], ["truncated", "rescued", "rescued"])
        self.assertTrue(all(r["chars_aligned"] is False for r in rows))
        for marker in ("[TRUNCATED]", "[RESCUED]"):
            self.assertIn(marker, err.getvalue())

    def test_invalid_resume(self) -> None:
        for args in (["--format", "jsonl"], ["--out", str(self.out)]):
            self.assertEqual(cli.main([str(self.root), "--resume", *args]), 2)
        self.assertFalse(self.out.exists())

    def test_pixel_parity(self) -> None:
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (3, 5), "red").save(self.paths[1], exif=exif)
        tif = self.root / "scan.tiff"
        Image.fromarray(np.arange(16, dtype=np.uint16).reshape(4, 4) * 4000).save(tif)
        Image.new("RGBA", (3, 4), (10, 20, 30, 75)).save(self.paths[0])
        for path in (self.paths[1], tif, self.paths[0]):
            image, digest = load_and_normalize_page(path)
            self.assertEqual(digest, hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(image.mode, "RGB")
            self.assertTrue(
                np.array_equal(
                    np.asarray(image), np.asarray(normalize_ancient_image(path))
                )
            )

    def test_windows(self) -> None:
        paths = self.paths + [self.root / "4.png", self.root / "5.png"]
        for p in paths[3:]:
            self.save(p)
        paths[1].write_bytes(b"broken")
        windows = []

        def generate(prompts: list) -> list:
            windows.append(
                [p["multi_modal_data"]["image"].getpixel((0, 0))[0] for p in prompts]
            )
            self.assertTrue(all(p["prompt"] == "OCR:" for p in prompts))
            result = SimpleNamespace(text="甲\n乙\\n丙", finish_reason="length")
            return [SimpleNamespace(outputs=[result]) for _ in prompts]

        args = (paths, generate, self.out, "m", "OCR:", 100, 2)
        self.assertEqual(run_vllm_batch(*args, False, self.root), 1)
        self.assertEqual(windows, [[1], [3, 4], [5]])
        self.assertEqual(len(self.read()), 5)
        for r in self.read():
            self.assertEqual(r["schema"], "glosstrace.page/1")
            self.assertEqual(r["backend"], "vllm")
            self.assertEqual(r["image"], str(self.root / r["source"]))
            self.assertEqual(r["params"], {"prompt": "OCR:", "max_tokens": 100})
            if r["source"] == "2.jpg":
                self.assertEqual(r["status"], "error")
                self.assertTrue(r["error"])
                continue
            self.assertEqual(r["text"], "甲乙丙")
            self.assertEqual(r["native_lines"], list("甲乙丙"))
            self.assertEqual(r["finish_reason"], "length")
            self.assertEqual(r["status"], "truncated")
        windows.clear()
        self.save(paths[1])
        self.assertEqual(run_vllm_batch(*args, True, self.root), 0)
        self.assertEqual(windows, [[2]])
        self.assertEqual(sorted(r["source"] for r in self.read()), [p.name for p in paths])

    def test_vllm_abort_empty_outputs_relative_root_and_precheck(self) -> None:
        # Test finish_reason='abort', finish_reason=None, and empty outputs list
        responses = [
            SimpleNamespace(outputs=[SimpleNamespace(text="甲", finish_reason="abort")]),
            SimpleNamespace(outputs=[]),
            SimpleNamespace(outputs=[SimpleNamespace(text="丙", finish_reason=None)]),
        ]

        def generate(prompts: list) -> list:
            self.assertEqual(len(prompts), 3)
            return responses

        orig_cwd = Path.cwd()
        try:
            os.chdir(self.root.parent)
            rel_root = Path(os.path.relpath(self.root, Path.cwd()))
            code = run_vllm_batch(
                self.paths, generate, self.out, "m", "OCR:", 100, 4, False, rel_root
            )
        finally:
            os.chdir(orig_cwd)
        self.assertEqual(code, 1)
        rows = self.read()
        self.assertEqual([r["status"] for r in rows], ["error", "error", "error"])
        self.assertEqual(rows[0]["finish_reason"], "abort")
        self.assertFalse(rows[0]["stats"]["eos"])
        self.assertIn("empty outputs", rows[1]["error"])
        self.assertIsNone(rows[2]["finish_reason"])
        self.assertFalse(rows[2]["stats"]["eos"])

        # Complete all 3 pages with finish_reason='stop'
        def generate_ok(prompts: list) -> list:
            return [
                SimpleNamespace(
                    outputs=[SimpleNamespace(text="甲", finish_reason="stop")]
                )
                for _ in prompts
            ]

        self.assertEqual(
            run_vllm_batch(
                self.paths, generate_ok, self.out, "m", "OCR:", 100, 4, False, self.root
            ),
            0,
        )
        rows = self.read()
        self.assertTrue(all(r["status"] == "ok" and r["stats"]["eos"] for r in rows))

        # main() --resume skips LLM load completely when all images are completed
        fake_vllm = SimpleNamespace(
            LLM=mock.MagicMock(side_effect=AssertionError("LLM should not be loaded")),
            SamplingParams=mock.MagicMock(),
        )
        with mock.patch.dict(sys.modules, {"vllm": fake_vllm}):
            out_buf = io.StringIO()
            with redirect_stdout(out_buf):
                rc = vllm_batch.main(
                    [
                        str(self.root),
                        "--model",
                        "m",
                        "--out",
                        str(self.out),
                        "--max-tokens",
                        "100",
                        "--resume",
                    ]
                )
        self.assertEqual(rc, 0)
        fake_vllm.LLM.assert_not_called()

        # main() --resume with middle corruption returns 2 before loading LLM
        self.out.write_bytes(b"{}\n{corrupt\n{}\n")
        with mock.patch.dict(sys.modules, {"vllm": fake_vllm}):
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                rc = vllm_batch.main(
                    [
                        str(self.root),
                        "--model",
                        "m",
                        "--out",
                        str(self.out),
                        "--max-tokens",
                        "100",
                        "--resume",
                    ]
                )
        self.assertEqual(rc, 2)
        self.assertIn("[错误]", err_buf.getvalue())
        fake_vllm.LLM.assert_not_called()

    def test_legacy_formats_and_multipage_single_success(self) -> None:
        for path, pages in ((self.paths[0], self.paths[:1]), (self.root, self.paths)):
            records = [
                {
                    "text": f"頁{p.stem}",
                    "diplomatic_text": f"頁{p.stem}",
                    "stats": {"eos": True, "rescued_non_eos": False},
                    "chars": [{"ch": c} for c in f"頁{p.stem}"],
                    "source": p.name,
                }
                for p in pages
            ]
            text = (
                "頁1"
                if len(pages) == 1
                else "=== 1.png ===\n頁1\n\n=== 2.jpg ===\n頁2\n\n=== 3.png ===\n頁3"
            )
            data = json.dumps(
                records[0] if len(pages) == 1 else records, ensure_ascii=False, indent=2
            )
            for fmt, expected in (("txt", text), ("json", data)):
                self.assertEqual(
                    cli.main([str(path), "--format", fmt, "--out", str(self.out)]), 0
                )
                self.assertEqual(self.out.read_text(encoding="utf-8"), expected)

        # 3-page directory with 2 broken and 1 good keeps array JSON and === source === header
        self.paths[0].write_bytes(b"broken")
        self.paths[1].write_bytes(b"broken")
        self.assertEqual(
            cli.main([str(self.root), "--format", "json", "--out", str(self.out)]), 1
        )
        parsed = json.loads(self.out.read_text(encoding="utf-8"))
        self.assertIsInstance(parsed, list)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["source"], "3.png")

        self.assertEqual(
            cli.main([str(self.root), "--format", "txt", "--out", str(self.out)]), 1
        )
        self.assertEqual(self.out.read_text(encoding="utf-8"), "=== 3.png ===\n頁3")

    def test_layout_passthrough_resume_cache_key_and_fault_isolation(self) -> None:
        created: list[dict] = []
        fail_names: set[str] = set()

        class FakeLayoutDetector:
            def __init__(self, weights_path: str | None = None, device: str | None = None):
                self.weights_path = Path(weights_path) if weights_path else Path("layout_yolo11s_v9_main.pt")
                self.device = device
                self.loaded = False
                self.calls: list[str] = []
                created.append({"weights": weights_path, "device": device, "instance": self})

            def ensure_loaded(self) -> None:
                self.loaded = True

            def detect(self, path: Path) -> dict:
                self.calls.append(path.name)
                if path.name in fail_names:
                    raise RuntimeError(f"layout failed on {path.name}")
                return {
                    "ok": True,
                    "detector": f"fake:{self.weights_path.name}",
                    "image_size": [4, 6],
                    "line_count": 1,
                    "lines": [{"index": 0, "bbox": [0, 0, 4, 6], "bbox_norm": [0.0, 0.0, 1.0, 1.0], "conf": 0.99}],
                    "elapsed_ms": 1.2,
                }

        cli.GlossTraceLayoutDetector = FakeLayoutDetector

        # 1. Baseline run without --layout omits layout field and never instantiates detector
        self.assertEqual(self.batch(), 0)
        rows = self.read()
        self.assertEqual(len(rows), 3)
        self.assertTrue(all("layout" not in r for r in rows))
        self.assertTrue(all(r["params"]["layout"] is False for r in rows))
        self.assertEqual(created, [])

        # 2. --resume with --layout detects param change (layout False -> True), reruns and passes layout verbatim
        self.assertEqual(self.batch("--resume", "--layout"), 0)
        self.assertEqual(len(self.reader.calls), 3)
        self.assertEqual(len(created), 1)
        self.assertTrue(created[-1]["instance"].loaded)
        rows = self.read()
        layout_rows = [r for r in rows if r["params"].get("layout") is True]
        self.assertEqual(len(layout_rows), 3)
        for row in layout_rows:
            self.assertEqual(row["params"]["layout_model"], "default")
            self.assertEqual(row["layout"]["detector"], "fake:layout_yolo11s_v9_main.pt")
            self.assertEqual(row["layout"]["line_count"], 1)
            self.assertEqual(row["layout"]["image_size"], [4, 6])

        # 3. Repeating --resume --layout skips all pages without loading OCR engine or layout detector
        created.clear()
        self.assertEqual(self.batch("--resume", "--layout"), 0)
        self.assertFalse(self.reader.loaded)
        self.assertEqual(self.reader.calls, [])
        self.assertEqual(created, [])

        # 4. Switching --layout-model invalidates cache key; relative vs absolute path normalizes identically
        weights_file = self.root / "custom_layout.pt"
        weights_file.write_bytes(b"pt")
        orig_cwd = Path.cwd()
        try:
            os.chdir(self.root.parent)
            rel_w = os.path.relpath(weights_file, Path.cwd())
            abs_w = str(weights_file.resolve())
            self.assertEqual(
                normalize_layout_model_fingerprint(rel_w),
                normalize_layout_model_fingerprint(abs_w),
            )
            self.assertEqual(self.batch("--resume", "--layout", "--layout-model", rel_w), 0)
        finally:
            os.chdir(orig_cwd)
        self.assertEqual(len(self.reader.calls), 3)
        self.assertEqual(len(created), 1)
        created.clear()
        self.assertEqual(self.batch("--resume", "--layout", "--layout-model", abs_w), 0)
        self.assertFalse(self.reader.loaded)
        self.assertEqual(self.reader.calls, [])
        self.assertEqual(created, [])

        # 5. Per-page layout failure is isolated and retried cleanly on --resume --layout
        iso_out = self.root / "out" / "iso_layout.jsonl"
        fail_names.add("2.jpg")
        self.assertEqual(
            cli.main([str(self.root), "--format", "jsonl", "--out", str(iso_out), "--layout"]),
            1,
        )
        iso_rows = [json.loads(line) for line in iso_out.read_bytes().splitlines()]
        self.assertEqual([r["status"] for r in iso_rows], ["ok", "error", "ok"])
        self.assertIn("layout failed on 2.jpg", iso_rows[1]["error"])
        self.assertNotIn("layout", iso_rows[1])
        self.assertEqual(iso_rows[0]["layout"]["line_count"], 1)
        fail_names.clear()
        self.assertEqual(
            cli.main([str(self.root), "--format", "jsonl", "--out", str(iso_out), "--layout", "--resume"]),
            0,
        )
        self.assertEqual(self.reader.calls, ["2.jpg"])
        final_rows = [json.loads(line) for line in iso_out.read_bytes().splitlines()]
        self.assertEqual(sorted(r["source"] for r in final_rows), ["1.png", "2.jpg", "3.png"])
        self.assertTrue(all(r["status"] == "ok" and r["layout"]["line_count"] == 1 for r in final_rows))

        # 6. Legacy --format json --layout continues attaching layout dict verbatim
        json_out = self.root / "out" / "single.json"
        self.assertEqual(
            cli.main([str(self.paths[0]), "--format", "json", "--layout", "--out", str(json_out)]),
            0,
        )
        parsed = json.loads(json_out.read_text(encoding="utf-8"))
        self.assertEqual(parsed["source"], "1.png")
        self.assertEqual(parsed["layout"]["detector"], "fake:layout_yolo11s_v9_main.pt")


if __name__ == "__main__":
    unittest.main()
