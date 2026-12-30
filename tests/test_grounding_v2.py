#!/usr/bin/env python3
"""Unit tests for GlossTrace v2.0 native <|LOC_k|> Grounding parser and LoRA resolver."""
from __future__ import annotations

import io
import os
import pathlib
import sys
import types
import zipfile
import tempfile
import unittest
from unittest import mock

from glosstrace_ocr.grounding import (
    _download_grounding_lora,
    _download_zip_with_progress,
    parse_loc_lines,
    resolve_grounding_lora,
)


class TestGroundingV2(unittest.TestCase):
    def test_parse_loc_lines_basic_and_clamping(self):
        raw = (
            "<|LOC_800|><|LOC_50|><|LOC_860|><|LOC_480|>大般若波羅蜜多經\n"
            "<|LOC_700|><|LOC_50|><|LOC_750|><|LOC_480|>唐三藏法師玄奘奉詔譯\n"
            "<|LOC_500|><|LOC_500|><|LOC_500|><|LOC_600|>degenerate_zero_width\n"
            "<|LOC_100|><|LOC_100|><|LOC_200|><|LOC_300|>   \n"
        )
        lines = parse_loc_lines(raw, width=1000, height=2000)
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0]["index"], 0)
        self.assertEqual(lines[0]["text"], "大般若波羅蜜多經")
        self.assertEqual(lines[0]["bbox"], [800.0, 100.0, 860.0, 960.0])
        self.assertEqual(lines[0]["bbox_norm"], [0.8, 0.05, 0.86, 0.48])
        self.assertEqual(lines[0]["loc"], [800, 50, 860, 480])
        self.assertEqual(lines[1]["index"], 1)
        self.assertEqual([ln["source_index"] for ln in lines], [0, 1])
        self.assertEqual(lines[1]["text"], "唐三藏法師玄奘奉詔譯")

    def test_parse_missing_newline_and_source_index_gap(self):
        # No newline between lines, and a degenerate middle group: the
        # surviving lines keep their raw group ordinals as source_index.
        raw = (
            "<|LOC_800|><|LOC_50|><|LOC_860|><|LOC_480|>甲乙"
            "<|LOC_500|><|LOC_500|><|LOC_500|><|LOC_600|>廢"
            "<|LOC_700|><|LOC_50|><|LOC_750|><|LOC_480|>丙丁"
        )
        lines = parse_loc_lines(raw, width=1000, height=2000)
        self.assertEqual([ln["text"] for ln in lines], ["甲乙", "丙丁"])
        self.assertEqual([ln["source_index"] for ln in lines], [0, 2])

    def test_parse_empty_and_invalid_dimensions(self):
        self.assertEqual(parse_loc_lines("", 1000, 1000), [])
        self.assertEqual(parse_loc_lines("<|LOC_1|><|LOC_2|><|LOC_3|><|LOC_4|>甲", 0, 1000), [])

    def test_resolve_grounding_lora_explicit_and_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "my_lora"
            p.mkdir()
            (p / "adapter_config.json").write_text("{}", encoding="utf-8")
            (p / "adapter_model.safetensors").write_bytes(b"fake")
            resolved = resolve_grounding_lora(p, allow_download=False)
            self.assertEqual(resolved, p.resolve())

            with self.assertRaises(FileNotFoundError):
                resolve_grounding_lora(pathlib.Path(tmp) / "missing_dir", allow_download=False)

    def test_offline_missing_lora_raises_fast(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"GLOSSTRACE_OFFLINE": "1", "GLOSSTRACE_GROUNDING_LORA": ""}):
                with mock.patch("glosstrace_ocr.grounding.DEFAULT_GROUNDING_CACHE_DIR", pathlib.Path(tmp) / "none"):
                    with mock.patch("glosstrace_ocr.grounding._is_valid_lora_dir", return_value=False):
                        with self.assertRaises(FileNotFoundError):
                            resolve_grounding_lora(None, allow_download=True)


class _FakeResponse:
    """Minimal urlopen response: chunked reads, headers, status."""

    def __init__(self, payload: bytes, status: int = 200):
        self._buf = io.BytesIO(payload)
        self.status = status
        self.headers = {"Content-Length": str(len(payload))}

    def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _lora_zip_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("grounding_lora_v2/adapter_config.json", "{}")
        zf.writestr("grounding_lora_v2/adapter_model.safetensors", b"weights")
    return buf.getvalue()


class TestGroundingDownload(unittest.TestCase):
    def test_download_with_progress_and_resume(self):
        payload = _lora_zip_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            part = pathlib.Path(tmp) / "lora.zip.part"
            part.write_bytes(payload[:10])  # earlier interrupted attempt
            seen = {}

            def fake_urlopen(req, timeout=60):
                seen["range"] = req.headers.get("Range")
                return _FakeResponse(payload[10:], status=206)

            with mock.patch("urllib.request.urlopen", fake_urlopen):
                _download_zip_with_progress("https://example.invalid/lora.zip", part)
            self.assertEqual(seen["range"], "bytes=10-")
            self.assertEqual(part.read_bytes(), payload)

    def test_download_restarts_when_range_ignored(self):
        payload = _lora_zip_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            part = pathlib.Path(tmp) / "lora.zip.part"
            part.write_bytes(b"stale-partial-junk")
            with mock.patch(
                "urllib.request.urlopen",
                lambda req, timeout=60: _FakeResponse(payload, status=200),
            ):
                _download_zip_with_progress("https://example.invalid/lora.zip", part)
            self.assertEqual(part.read_bytes(), payload)

    def test_download_grounding_lora_installs_and_cleans_part(self):
        payload = _lora_zip_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            cache = pathlib.Path(tmp) / "grounding_lora_v2"
            with mock.patch(
                "urllib.request.urlopen",
                lambda req, timeout=60: _FakeResponse(payload),
            ):
                result = _download_grounding_lora(
                    url="https://example.invalid/lora.zip", cache_dir=cache
                )
            self.assertEqual(result, cache)
            self.assertTrue((cache / "adapter_config.json").is_file())
            self.assertTrue((cache / "adapter_model.safetensors").is_file())
            self.assertFalse((pathlib.Path(tmp) / "glosstrace_v2_grounding_lora.zip.part").exists())

    def test_hub_auto_prefers_modelscope_then_falls_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = pathlib.Path(tmp) / "grounding_lora_v2"
            fake_ms = types.ModuleType("modelscope")

            def fake_snapshot(model_id, allow_patterns=None, local_dir=None):
                self.assertEqual(allow_patterns, ["grounding_lora_v2/*"])
                dest = pathlib.Path(local_dir) / "grounding_lora_v2"
                dest.mkdir(parents=True)
                (dest / "adapter_config.json").write_text("{}", encoding="utf-8")
                (dest / "adapter_model.safetensors").write_bytes(b"weights")
                return local_dir

            fake_ms.snapshot_download = fake_snapshot
            env = {"GLOSSTRACE_GROUNDING_LORA": "", "GLOSSTRACE_OFFLINE": "",
                   "GLOSSTRACE_GROUNDING_RELEASE_URL": ""}
            with mock.patch.dict(os.environ, env), \
                 mock.patch.dict(sys.modules, {"modelscope": fake_ms}), \
                 mock.patch("glosstrace_ocr.grounding.DEFAULT_GROUNDING_CACHE_DIR", cache), \
                 mock.patch("glosstrace_ocr.grounding._download_grounding_lora") as gh:
                # resolve checks local candidates first; force them invalid
                # except the (not yet existing) cache dir.
                with mock.patch(
                    "glosstrace_ocr.grounding._is_valid_lora_dir",
                    side_effect=lambda p: (p / "adapter_config.json").is_file(),
                ):
                    result = resolve_grounding_lora(None, allow_download=True, hub="auto")
            self.assertEqual(result, cache)
            self.assertTrue((cache / "adapter_model.safetensors").is_file())
            gh.assert_not_called()

    def test_hub_github_skips_modelscope(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = pathlib.Path(tmp) / "grounding_lora_v2"
            env = {"GLOSSTRACE_GROUNDING_LORA": "", "GLOSSTRACE_OFFLINE": "",
                   "GLOSSTRACE_GROUNDING_RELEASE_URL": ""}
            with mock.patch.dict(os.environ, env), \
                 mock.patch("glosstrace_ocr.grounding.DEFAULT_GROUNDING_CACHE_DIR", cache), \
                 mock.patch(
                     "glosstrace_ocr.grounding._download_grounding_lora_modelscope"
                 ) as ms, \
                 mock.patch(
                     "glosstrace_ocr.grounding._download_grounding_lora",
                     return_value=cache,
                 ) as gh, \
                 mock.patch(
                     "glosstrace_ocr.grounding._is_valid_lora_dir", return_value=False
                 ):
                result = resolve_grounding_lora(None, allow_download=True, hub="github")
            self.assertEqual(result, cache)
            ms.assert_not_called()
            gh.assert_called_once()


if __name__ == "__main__":
    unittest.main()
