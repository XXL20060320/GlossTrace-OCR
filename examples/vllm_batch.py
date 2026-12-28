#!/usr/bin/env python3
"""Optional high-throughput offline batch OCR for GlossTrace-V4.1-Champion-0.9B using vLLM.

Note:
  - Official vLLM primarily supports Linux + NVIDIA CUDA GPUs.
  - Windows / macOS / low-VRAM users should use the default `cli.py` (native `transformers`).
  - Uses the EXACT same model weights with zero modifications.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time
from collections.abc import Callable, Sequence

from PIL import Image

try:
    __import__("glosstrace_ocr")
except ModuleNotFoundError:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from glosstrace_ocr.image_io import clean_display_text, normalize_ancient_image
from glosstrace_ocr.jsonl_io import (
    JsonlPageWriter,
    build_page_record,
    file_sha256,
    normalize_model_fingerprint,
    prepare_resume_jsonl,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}


def load_and_normalize_page(
    path: pathlib.Path, *, digest: str | None = None
) -> tuple[Image.Image, str]:
    digest = digest or file_sha256(path)
    return normalize_ancient_image(path), digest


def _relative_source(path: pathlib.Path, resolved_root: pathlib.Path) -> str:
    return path.resolve().relative_to(resolved_root).as_posix()


def run_vllm_batch(
    imgs: Sequence[pathlib.Path],
    generate_fn: Callable,
    out_path: pathlib.Path,
    model_id: str,
    prompt: str,
    max_tokens: int,
    batch_size: int,
    resume: bool,
    input_root: pathlib.Path,
    *,
    completed: set[tuple[str, str]] | None = None,
) -> int:
    if batch_size < 1:
        raise ValueError("batch_size 必须 >= 1")
    normalized_model = normalize_model_fingerprint(model_id)
    params = {"prompt": prompt, "max_tokens": max_tokens}
    if completed is None:
        completed = (
            prepare_resume_jsonl(out_path, "vllm", normalized_model, params)
            if resume
            else set()
        )
    resolved_root = input_root.resolve()
    failed = False
    with JsonlPageWriter(out_path, append=resume) as writer:
        for start in range(0, len(imgs), batch_size):
            prompts = []
            pages = []
            for path in imgs[start : start + batch_size]:
                fields = {
                    "source": path.name,
                    "backend": "vllm",
                    "model": normalized_model,
                    "params": params,
                    "sha256": None,
                }
                extra = {"image": str(path), "finish_reason": None}
                try:
                    source = _relative_source(path, resolved_root)
                    fields["source"] = source
                    fields["sha256"] = file_sha256(path)
                    if (source, fields["sha256"]) in completed:
                        continue
                    image, _ = load_and_normalize_page(path, digest=fields["sha256"])
                except Exception as exc:  # noqa: BLE001 - isolate page failures
                    failed = True
                    writer.write_record(
                        build_page_record(
                            **fields, extra=extra, error=f"{type(exc).__name__}: {exc}"
                        )
                    )
                    continue
                pages.append((fields, extra))
                prompts.append({"prompt": prompt, "multi_modal_data": {"image": image}})
            if not prompts:
                continue
            for (fields, extra), output in zip(
                pages, generate_fn(prompts), strict=True
            ):
                outputs = getattr(output, "outputs", None)
                if not outputs:
                    failed = True
                    writer.write_record(
                        build_page_record(
                            **fields,
                            extra=extra,
                            error="RuntimeError: vLLM returned empty outputs",
                        )
                    )
                    continue
                result = outputs[0]
                finish_reason = result.finish_reason
                extra["finish_reason"] = finish_reason
                lines = result.text.replace("\\n", "\n").splitlines()
                cleaned_text = clean_display_text(result.text)
                native_lines = [
                    text for line in lines if (text := clean_display_text(line))
                ]
                if finish_reason in ("abort", None):
                    failed = True
                    writer.write_record(
                        build_page_record(
                            **fields,
                            extra=extra,
                            text=cleaned_text,
                            native_lines=native_lines,
                            stats={"eos": False, "rescued_non_eos": False},
                            error=f"RuntimeError: vLLM generation did not complete (finish_reason={finish_reason!r})",
                        )
                    )
                    continue
                writer.write_record(
                    build_page_record(
                        **fields,
                        extra=extra,
                        text=cleaned_text,
                        native_lines=native_lines,
                        stats={
                            "eos": finish_reason == "stop",
                            "rescued_non_eos": False,
                        },
                    )
                )
    return int(failed)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="GlossTrace-OCR vLLM offline batch inference (Linux + CUDA)"
    )
    ap.add_argument("input_dir", type=pathlib.Path, help="包含古籍书影图片的目录")
    ap.add_argument(
        "--model", required=True, help="本地 GlossTrace-V4.1-Champion-0.9B 模型目录"
    )
    ap.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path("vllm_batch.jsonl"),
        help="输出 JSONL 路径",
    )
    ap.add_argument("--prompt", default="OCR:", help="推理提示词（默认 OCR:）")
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--max-num-batched-tokens", type=int, default=32768)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)
    if args.batch_size < 1:
        ap.error("--batch-size 必须 >= 1")

    imgs = sorted(
        p
        for p in args.input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not imgs:
        print(
            f"[GlossTrace-vLLM] 在 {args.input_dir} 下未找到图片文件。", file=sys.stderr
        )
        return 1

    normalized_model = normalize_model_fingerprint(args.model)
    resume_params = {"prompt": args.prompt, "max_tokens": args.max_tokens}
    completed: set[tuple[str, str]] | None = None
    if args.resume:
        try:
            completed = prepare_resume_jsonl(
                args.out, "vllm", normalized_model, resume_params
            )
        except ValueError as exc:
            print(f"[错误] {exc}", file=sys.stderr)
            return 2
        resolved_root = args.input_dir.resolve()
        has_pending = False
        for path in imgs:
            try:
                source = _relative_source(path, resolved_root)
                digest = file_sha256(path)
            except Exception:
                has_pending = True
                break
            if (source, digest) not in completed:
                has_pending = True
                break
        if not has_pending:
            print(
                f"[GlossTrace-vLLM] 所有 {len(imgs)} 张图片均已完成，跳过模型加载。",
                flush=True,
            )
            return 0

    try:
        from vllm import LLM, SamplingParams
    except ImportError:
        print(
            "[GlossTrace-vLLM] 未检测到 vllm。\n"
            "官方 vLLM 主要支持 Linux + NVIDIA CUDA 环境，请在该环境下按需安装：\n"
            "    pip install -r requirements-vllm.txt\n"
            "Windows / macOS / 普通笔记本用户请继续使用默认 `python cli.py <图片>`（原生 transformers）。",
            file=sys.stderr,
        )
        return 1

    t_load = time.perf_counter()
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        enable_prefix_caching=False,
    )
    print(
        f"[GlossTrace-vLLM] 模型加载完成（{time.perf_counter() - t_load:.2f}s），共 {len(imgs)} 张图片。",
        flush=True,
    )

    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    t0 = time.perf_counter()
    code = run_vllm_batch(
        imgs,
        lambda prompts: llm.generate(prompts, params),
        args.out,
        args.model,
        args.prompt,
        args.max_tokens,
        args.batch_size,
        args.resume,
        args.input_dir,
        completed=completed,
    )
    dt = time.perf_counter() - t0
    print(f"[GlossTrace-vLLM] 总耗时 {dt:.2f}s -> {args.out}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
