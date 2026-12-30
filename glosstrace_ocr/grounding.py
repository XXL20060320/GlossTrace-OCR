#!/usr/bin/env python3
"""Native <|LOC_k|> 1:1 Grounding LoRA support for GlossTrace-OCR v2.0.

Replaces external YOLO line detectors with native 4-token discrete coordinates
(`<|LOC_x1|><|LOC_y1|><|LOC_x2|><|LOC_y2|>text`) emitted in a single VLM forward pass:
  - 1:1 native line-box <-> text binding (zero post-hoc alignment drift on searchable PDFs)
  - Zero external detection frameworks (no YOLO / OpenCV / mmcv / PaddlePaddle)
  - Optional ~141 MB LoRA adapter: pure `OCR:` mode uses untouched GlossTrace-V4.1 weights (0.00% drift)
"""
from __future__ import annotations

import os
import pathlib
import re
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from typing import Any, Dict, List, Optional, Union

DEFAULT_CACHE_DIR = pathlib.Path.home() / ".cache" / "glosstrace"
DEFAULT_GROUNDING_CACHE_DIR = DEFAULT_CACHE_DIR / "grounding_lora_v2"
DEFAULT_GROUNDING_RELEASE_URL = os.environ.get(
    "GLOSSTRACE_GROUNDING_RELEASE_URL",
    "https://github.com/qikasnowman/GlossTrace-OCR/releases/download/v2.0.0/glosstrace_v2_grounding_lora.zip",
)
# ModelScope mirror of the LoRA adapter, expected under this sub-directory of
# the main model repo so `--hub auto` can fetch it at domestic full speed
# without re-downloading the 1.7 GB base weights. Both are overridable in
# case the adapter is published as its own ModelScope repo instead.
DEFAULT_GROUNDING_MODELSCOPE_ID = os.environ.get(
    "GLOSSTRACE_GROUNDING_MODELSCOPE_ID",
    "snowfallingQWQ/GlossTrace-V4.1-Champion-0.9B",
)
DEFAULT_GROUNDING_MODELSCOPE_SUBDIR = os.environ.get(
    "GLOSSTRACE_GROUNDING_MODELSCOPE_SUBDIR",
    "grounding_lora_v2",
).strip("/")

LOC_LINE_RE = re.compile(
    # Line text stops at a newline or at the next LOC group, so a missing
    # newline between lines cannot swallow the rest of the page.
    r"<\|LOC_(\d+)\|><\|LOC_(\d+)\|><\|LOC_(\d+)\|><\|LOC_(\d+)\|>"
    r"((?:(?!<\|LOC_\d+\|>)[^\n])*)"
)


def parse_loc_lines(raw_text: str, width: int, height: int) -> List[Dict[str, Any]]:
    """Parse native `<|LOC_x1|><|LOC_y1|><|LOC_x2|><|LOC_y2|>text` lines into pixel & normalized boxes."""
    if not raw_text or width <= 0 or height <= 0:
        return []
    lines: List[Dict[str, Any]] = []
    for source_index, match in enumerate(LOC_LINE_RE.finditer(raw_text)):
        lx1 = max(0, min(1000, int(match.group(1))))
        ly1 = max(0, min(1000, int(match.group(2))))
        lx2 = max(0, min(1000, int(match.group(3))))
        ly2 = max(0, min(1000, int(match.group(4))))
        if lx2 <= lx1 or ly2 <= ly1:
            continue
        text = match.group(5).replace("\\n", "").replace("\r", "").strip()
        if not text:
            continue
        x1 = round(lx1 / 1000.0 * width, 1)
        y1 = round(ly1 / 1000.0 * height, 1)
        x2 = round(lx2 / 1000.0 * width, 1)
        y2 = round(ly2 / 1000.0 * height, 1)
        lines.append({
            "index": len(lines),
            # Ordinal of the raw LOC group this line came from; degenerate or
            # empty groups are dropped, so index and source_index can differ.
            # Lets callers map per-token data (e.g. char confidences) back to
            # the line it was generated with.
            "source_index": source_index,
            "bbox": [x1, y1, x2, y2],
            "bbox_norm": [
                round(lx1 / 1000.0, 4),
                round(ly1 / 1000.0, 4),
                round(lx2 / 1000.0, 4),
                round(ly2 / 1000.0, 4),
            ],
            "loc": [lx1, ly1, lx2, ly2],
            "text": text,
        })
    return lines


def _is_valid_lora_dir(path: pathlib.Path) -> bool:
    return (
        path.is_dir()
        and (path / "adapter_config.json").is_file()
        and (
            (path / "adapter_model.safetensors").is_file()
            or (path / "adapter_model.bin").is_file()
        )
    )


def _download_zip_with_progress(url: str, zip_tmp: pathlib.Path) -> None:
    """Download url to zip_tmp in chunks, printing progress and resuming.

    An existing zip_tmp is resumed with a Range request when the server
    honours it (HTTP 206); if the server ignores Range (HTTP 200) the file
    is restarted from scratch. The partial file is never deleted here, so a
    failed attempt can resume where it stopped.
    """
    offset = zip_tmp.stat().st_size if zip_tmp.is_file() else 0
    headers = {"User-Agent": "GlossTrace-OCR/2.0"}
    if offset > 0:
        headers["Range"] = f"bytes={offset}-"
    req = urllib.request.Request(url, headers=headers)
    try:
        resp_ctx = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as exc:
        # 416: the partial file already covers the whole resource.
        if exc.code == 416 and offset > 0:
            print(f"[GlossTrace] Grounding LoRA 已下载完整（{offset / (1024**2):.1f} MB），跳过下载", flush=True)
            return
        raise
    with resp_ctx as resp:
        status = int(getattr(resp, "status", 200) or 200)
        content_length = int(resp.headers.get("Content-Length", "0") or 0)
        if offset > 0 and status == 206:
            mode = "ab"
            total = offset + content_length if content_length else 0
            print(f"[GlossTrace] 断点续传 Grounding LoRA：已下 {offset / (1024**2):.1f} MB", flush=True)
        else:
            if offset > 0:
                print("[GlossTrace] 服务器不支持断点续传，Grounding LoRA 重新下载", flush=True)
            offset = 0
            mode = "wb"
            total = content_length
        done = offset
        started = time.time()
        last_pct = -1
        last_report_mb = -1
        with open(zip_tmp, mode) as wf:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                wf.write(chunk)
                done += len(chunk)
                elapsed = max(0.001, time.time() - started)
                speed = (done - offset) / elapsed / (1024**2)
                if total > 0:
                    pct = int(done * 100 / total)
                    if pct >= last_pct + 5 or pct == 100:
                        eta = (total - done) / max(1.0, (done - offset) / elapsed)
                        print(
                            f"[GlossTrace] Grounding LoRA 下载进度：{pct}% "
                            f"({done / (1024**2):.0f}/{total / (1024**2):.0f} MB, {speed:.1f} MB/s, 剩余约 {eta:.0f}s)",
                            flush=True,
                        )
                        last_pct = pct
                else:
                    done_mb = int(done / (1024**2))
                    if done_mb >= last_report_mb + 10:
                        print(
                            f"[GlossTrace] Grounding LoRA 下载中：{done / (1024**2):.0f} MB ({speed:.1f} MB/s)",
                            flush=True,
                        )
                        last_report_mb = done_mb
    if total > 0 and done < total:
        raise RuntimeError(f"Grounding LoRA 下载不完整（{done}/{total} 字节），可重跑续传")


def _install_lora_from_tree(found_root: pathlib.Path, cache_dir: pathlib.Path) -> pathlib.Path:
    """Move the first valid LoRA dir under found_root into cache_dir."""
    found = None
    if _is_valid_lora_dir(found_root):
        found = found_root
    else:
        for sub in sorted(found_root.rglob("adapter_config.json")):
            if _is_valid_lora_dir(sub.parent):
                found = sub.parent
                break
    if found is None:
        raise RuntimeError("下载内容中缺少 adapter_config.json / adapter_model.safetensors")
    if found.resolve() == cache_dir.resolve():
        return cache_dir
    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)
    # Copy rather than move: the source may be a ModelScope cache directory
    # that other tools still reference.
    shutil.copytree(str(found), str(cache_dir))
    print(f"[GlossTrace] v2.0 Grounding LoRA 已就绪：{cache_dir}", flush=True)
    return cache_dir


def _download_grounding_lora(
    url: str = DEFAULT_GROUNDING_RELEASE_URL,
    cache_dir: pathlib.Path = DEFAULT_GROUNDING_CACHE_DIR,
) -> pathlib.Path:
    """Download the LoRA zip from GitHub Release with progress + resume."""
    if _is_valid_lora_dir(cache_dir):
        return cache_dir
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    zip_tmp = cache_dir.parent / "glosstrace_v2_grounding_lora.zip.part"
    print(f"[GlossTrace] 本地未找到 v2.0 Grounding LoRA，正在从官方 Release 自动下载...\n  {url}", flush=True)
    last_err: Optional[Exception] = None
    for attempt in range(1, 4):
        try:
            _download_zip_with_progress(url, zip_tmp)
            break
        except Exception as exc:
            last_err = exc
            if attempt < 3:
                print(f"[GlossTrace] Grounding LoRA 下载中断（{exc}），正在第 {attempt + 1} 次重试（断点续传）...", flush=True)
                time.sleep(2.0)
    else:
        raise RuntimeError(
            f"Grounding LoRA 下载失败（{last_err}）；已保留断点文件 {zip_tmp}，重跑可续传"
        ) from last_err

    extract_tmp = cache_dir.parent / "_grounding_extract_tmp"
    if extract_tmp.exists():
        shutil.rmtree(extract_tmp, ignore_errors=True)
    try:
        with zipfile.ZipFile(zip_tmp, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                raise RuntimeError(f"Grounding LoRA 压缩包 CRC 校验失败：{bad}")
            try:
                zf.extractall(extract_tmp, filter="data")
            except TypeError:  # very old Python without PEP 706 filters
                zf.extractall(extract_tmp)
        result = _install_lora_from_tree(extract_tmp, cache_dir)
    finally:
        shutil.rmtree(extract_tmp, ignore_errors=True)
    zip_tmp.unlink(missing_ok=True)
    return result


def _download_grounding_lora_modelscope(
    cache_dir: pathlib.Path = DEFAULT_GROUNDING_CACHE_DIR,
    model_id: str = DEFAULT_GROUNDING_MODELSCOPE_ID,
    subdir: str = DEFAULT_GROUNDING_MODELSCOPE_SUBDIR,
) -> pathlib.Path:
    """Fetch only the LoRA sub-directory from ModelScope (domestic mirror)."""
    if _is_valid_lora_dir(cache_dir):
        return cache_dir
    from modelscope import snapshot_download

    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = cache_dir.parent / "_grounding_modelscope_tmp"
    if staging.exists():
        shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    pattern = f"{subdir}/*" if subdir else None
    print(
        f"[GlossTrace] 本地未找到 v2.0 Grounding LoRA，正在从 ModelScope 魔搭下载 "
        f"{model_id}" + (f" 的 {subdir}/ 子目录" if subdir else "") + " ...",
        flush=True,
    )
    try:
        try:
            local_dir = snapshot_download(
                model_id,
                allow_patterns=[pattern] if pattern else None,
                local_dir=str(staging),
            )
        except TypeError:
            # Older modelscope without allow_patterns/local_dir support.
            local_dir = snapshot_download(model_id)
        result = _install_lora_from_tree(pathlib.Path(local_dir), cache_dir)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return result


def resolve_grounding_lora(
    lora_path: Optional[Union[str, pathlib.Path]] = None,
    allow_download: bool = True,
    hub: str = "auto",
) -> pathlib.Path:
    """Resolve local v2.0 Grounding LoRA directory, downloading if needed.

    hub mirrors the base-model `--hub` choice: "auto" prefers the ModelScope
    mirror when modelscope is installed and falls back to the GitHub Release
    zip; "modelscope"/"ms" forces ModelScope; "github" forces the Release
    zip. An explicitly configured GLOSSTRACE_GROUNDING_RELEASE_URL also
    forces the Release zip in auto mode.
    """
    if lora_path:
        p = pathlib.Path(lora_path).expanduser().resolve()
        if _is_valid_lora_dir(p):
            return p
        raise FileNotFoundError(
            f"找不到有效的 Grounding LoRA 目录（需含 adapter_config.json 与 adapter_model.safetensors）：{p}"
        )

    pkg_root = pathlib.Path(__file__).resolve().parent.parent
    candidates: List[pathlib.Path] = []
    env_p = os.environ.get("GLOSSTRACE_GROUNDING_LORA", "").strip()
    if env_p:
        candidates.append(pathlib.Path(env_p).expanduser())
    candidates.extend([
        pkg_root / "weights" / "lora_v2_1mp_full",
        pkg_root / "models" / "grounding_lora_v2",
        DEFAULT_GROUNDING_CACHE_DIR,
    ])
    for cand in candidates:
        if _is_valid_lora_dir(cand):
            return cand.resolve()

    if allow_download and os.environ.get("GLOSSTRACE_OFFLINE", "").strip().lower() not in ("1", "true", "yes"):
        hub_choice = (hub or os.environ.get("GLOSSTRACE_HUB", "auto")).strip().lower()
        custom_url = bool(os.environ.get("GLOSSTRACE_GROUNDING_RELEASE_URL", "").strip())
        try:
            if hub_choice in ("modelscope", "ms"):
                try:
                    return _download_grounding_lora_modelscope(cache_dir=DEFAULT_GROUNDING_CACHE_DIR)
                except ImportError as exc:
                    raise RuntimeError(
                        "已指定 ModelScope 源但未安装 modelscope，请先执行 `pip install modelscope`，"
                        "或使用 GitHub Release 源（`--hub github`）。"
                    ) from exc
            if hub_choice == "auto" and not custom_url:
                try:
                    return _download_grounding_lora_modelscope(cache_dir=DEFAULT_GROUNDING_CACHE_DIR)
                except ImportError:
                    pass  # modelscope not installed: use GitHub Release below
                except Exception as exc:
                    print(
                        f"[GlossTrace] 魔搭拉取 Grounding LoRA 异常（{exc}），"
                        "自动回退至 GitHub Release v2.0.0 ...",
                        flush=True,
                    )
            return _download_grounding_lora(cache_dir=DEFAULT_GROUNDING_CACHE_DIR)
        except Exception as exc:
            raise FileNotFoundError(
                f"未找到本地 v2.0 Grounding LoRA，且自动下载失败（{exc}）。"
                "请手动从 Release v2.0.0 下载解压后通过 `--grounding-lora <dir>` 指定。"
            ) from exc

    raise FileNotFoundError(
        "未找到本地 v2.0 Grounding LoRA 权重。请联网自动下载，或通过 `--grounding-lora <dir>` 指定本地目录。"
    )
