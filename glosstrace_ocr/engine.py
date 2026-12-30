#!/usr/bin/env python3
"""Cross-platform, memory-safe inference engine for GlossTrace-V4.1-Champion-0.9B.

Compatibility & stability guarantees:
  - Auto device selection: NVIDIA CUDA (BF16 on Ampere+/Ada/Blackwell, FP16 on Turing/Volta)
    -> Apple Silicon MPS (FP16 + safe CPU fallback) -> CPU (FP32)
  - Offline local model dir OR automatic download from ModelScope (CN) / HuggingFace
  - Safe ancient-book image normalization: EXIF transpose, 16-bit TIFF, CMYK, RGBA, 1-bit scans
  - Graceful CUDA OOM auto-retry at reduced resolution
  - Lossless multi-byte UTF-8 token decoding (zero U+FFFD on CJK Ext-B..G glyphs)
  - Deterministic non-EOS 3-strip vertical-projection safety rescue
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import pathlib
import platform
import re
import shutil
import sys
import threading
import time
import urllib.request
import zipfile
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from .char_details import annotate_suspects
from .char_details import is_cjk_char as _is_cjk_char  # noqa: F401  (backward-compat alias)
from .image_io import clean_display_text, normalize_ancient_image

# Enable safe CPU fallback for any rare unsupported op on macOS Apple Silicon MPS
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

try:
    import opencc
    _CC_T2S = opencc.OpenCC("t2s")
except Exception:
    _CC_T2S = None

DEFAULT_RELEASE_BASE = os.environ.get(
    "GLOSSTRACE_RELEASE_BASE",
    "https://github.com/qikasnowman/GlossTrace-OCR/releases/download/v1.0.0",
)
DEFAULT_RELEASE_URL = f"{DEFAULT_RELEASE_BASE}/release_manifest.json"
DEFAULT_MODELSCOPE_ID = os.environ.get(
    "GLOSSTRACE_MODELSCOPE_ID",
    "snowfallingQWQ/GlossTrace-V4.1-Champion-0.9B",
)
DEFAULT_REPO_ID = os.environ.get("GLOSSTRACE_MODEL_ID", "")
DEFAULT_CACHE_DIR = pathlib.Path(
    os.environ.get("GLOSSTRACE_CACHE_DIR", str(pathlib.Path.home() / ".cache" / "glosstrace"))
)
DEFAULT_MAX_EDGE = 1003520
_LOC_TOKEN_RE = re.compile(r"<\|LOC_\d+\|>")
DEFAULT_MIN_EDGE = 112896


def to_simplified(s: str) -> str:
    if _CC_T2S is None:
        return s
    return _CC_T2S.convert(s)


def detect_best_device(preferred: str = "auto") -> Tuple[str, torch.dtype, str]:
    """Select the safest compatible (device_str, torch_dtype, human_label) across Windows/macOS/Linux."""
    pref = (preferred or "auto").strip().lower()

    if pref in ("auto", "cuda") and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        # RTX 30/40/50 & A100/H100 support native BF16; older RTX 20xx / T4 / V100 fall back safely to FP16
        use_bf16 = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
        dtype = torch.bfloat16 if use_bf16 else torch.float16
        prec = "BF16" if use_bf16 else "FP16"
        return "cuda", dtype, f"{gpu_name} (CUDA {prec})"

    mps_avail = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    if pref in ("auto", "mps") and mps_avail:
        # FP16 is universally supported across macOS 13+ M1/M2/M3/M4
        return "mps", torch.float16, "Apple Silicon (MPS FP16)"

    if pref == "cuda" and not torch.cuda.is_available():
        print("[GlossTrace] 未检测到可用 CUDA GPU，已自动回退到 CPU FP32 模式。", file=sys.stderr)
    elif pref == "mps" and not mps_avail:
        print("[GlossTrace] 未检测到可用 Apple MPS，已自动回退到 CPU FP32 模式。", file=sys.stderr)

    return "cpu", torch.float32, f"CPU ({platform.processor() or platform.machine()}, FP32)"


def _get_peak_vram_gb(device_str: str) -> float:
    """Return allocated VRAM in GiB without breaking older PyTorch/MPS APIs."""
    if device_str == "cuda":
        return round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    if device_str == "mps":
        mps = getattr(torch, "mps", None)
        for attr in ("driver_allocated_memory", "current_allocated_memory"):
            try:
                get_memory = getattr(mps, attr, None)
                if callable(get_memory):
                    return round(get_memory() / (1024**3), 3)
            except Exception:
                continue
    return 0.0


def _download_file_with_retry(url: str, dst: pathlib.Path, expected_bytes: int = 0, expected_sha256: str = "", label: str = "") -> None:
    """Download a single release asset with resume-skip if already verified and 3 automatic retries."""
    if dst.is_file() and expected_bytes > 0 and dst.stat().st_size == expected_bytes:
        if not expected_sha256:
            return
        h = hashlib.sha256()
        with open(dst, "rb") as rf:
            for blk in iter(lambda: rf.read(4 * 1024 * 1024), b""):
                h.update(blk)
        if h.hexdigest() == expected_sha256:
            print(f"[GlossTrace] 已命中本地分卷缓存：{dst.name}", flush=True)
            return

    part_tmp = dst.with_suffix(dst.suffix + ".part")
    last_err: Optional[Exception] = None
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "GlossTrace-OCR/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(part_tmp, "wb") as wf:
                total = int(resp.headers.get("Content-Length", "0") or expected_bytes or 0)
                done = 0
                last_pct = -1
                h = hashlib.sha256()
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    wf.write(chunk)
                    h.update(chunk)
                    done += len(chunk)
                    if total > 0:
                        pct = int(done * 100 / total)
                        if pct >= last_pct + 20 or pct == 100:
                            print(f"[GlossTrace] {label} 下载进度：{pct}% ({done / (1024**2):.0f}/{total / (1024**2):.0f} MB)", flush=True)
                            last_pct = pct
            if expected_sha256 and h.hexdigest() != expected_sha256:
                raise RuntimeError(f"SHA256 校验不一致：{dst.name}")
            part_tmp.replace(dst)
            return
        except Exception as exc:
            last_err = exc
            part_tmp.unlink(missing_ok=True)
            if attempt < 3:
                print(f"[GlossTrace] {dst.name} 下载中断，正在第 {attempt + 1} 次重试...", flush=True)
                time.sleep(2.0)
    raise RuntimeError(f"下载失败 ({url})：{last_err}")


def _download_from_github_release(base_url: str = DEFAULT_RELEASE_BASE, cache_root: pathlib.Path = DEFAULT_CACHE_DIR) -> pathlib.Path:
    """Download, verify SHA256, reassemble, and extract GlossTrace-V4.1-Champion-0.9B from GitHub Release v1.0.0."""
    target_dir = cache_root / "GlossTrace-V4.1-Champion-0.9B"
    if (target_dir / "config.json").is_file() and (target_dir / "model.safetensors").is_file():
        return target_dir

    cache_root.mkdir(parents=True, exist_ok=True)
    parts_dir = cache_root / "_release_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    man_url = f"{base_url.rstrip('/')}/release_manifest.json"
    print(f"[GlossTrace] 正在获取官方 GitHub Release v1.0.0 权重清单：\n  {man_url}", flush=True)
    try:
        req = urllib.request.Request(man_url, headers={"User-Agent": "GlossTrace-OCR/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            manifest = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(
            f"无法连接 GitHub Release ({man_url})：{exc}\n"
            f"可通过 --model 或环境变量 GLOSSTRACE_MODEL_DIR 指定本地权重目录。"
        ) from exc

    parts = manifest.get("parts") or []
    if not parts:
        raise RuntimeError("release_manifest.json 分卷列表为空")

    part_paths: List[pathlib.Path] = []
    for idx, pinfo in enumerate(parts, 1):
        pname = pinfo["name"]
        purl = f"{base_url.rstrip('/')}/{pname}"
        pdst = parts_dir / pname
        _download_file_with_retry(
            purl,
            pdst,
            expected_bytes=int(pinfo.get("bytes", 0)),
            expected_sha256=str(pinfo.get("sha256", "")),
            label=f"分卷 [{idx}/{len(parts)}] {pname}",
        )
        part_paths.append(pdst)

    merged_zip = cache_root / "GlossTrace-V4.1-Champion-0.9B.zip.merged"
    print("[GlossTrace] 分卷校验通过，正在流式拼合与解压模型权重...", flush=True)
    try:
        with open(merged_zip, "wb") as out_f:
            for pp in part_paths:
                with open(pp, "rb") as in_f:
                    shutil.copyfileobj(in_f, out_f, length=8 * 1024 * 1024)
        with zipfile.ZipFile(merged_zip, "r") as zf:
            zf.extractall(cache_root)
    finally:
        merged_zip.unlink(missing_ok=True)
        shutil.rmtree(parts_dir, ignore_errors=True)

    if not (target_dir / "config.json").is_file():
        raise RuntimeError(f"解压后的目录缺少 config.json：{target_dir}")
    print(f"[GlossTrace] 模型已就绪：{target_dir}", flush=True)
    return target_dir


def resolve_model_source(
    model_path_or_id: Optional[Union[str, pathlib.Path]] = None,
    hub: str = "auto",
    allow_download: bool = True,
) -> Tuple[str, bool]:
    """Resolve local model dir, cached GitHub Release weights, or explicit HF/ModelScope repo ID.
    Returns (resolved_path_or_repo_id, local_files_only).
    """
    candidates: List[pathlib.Path] = []
    if model_path_or_id:
        p = pathlib.Path(str(model_path_or_id))
        if p.is_dir():
            return str(p.resolve()), True
    else:
        env_dir = os.environ.get("GLOSSTRACE_MODEL_DIR")
        if env_dir:
            candidates.append(pathlib.Path(env_dir))
        pkg_root = pathlib.Path(__file__).resolve().parent.parent
        candidates.extend([
            pkg_root / "models" / "GlossTrace-V4.1-Champion-0.9B",
            pkg_root.parent / "models" / "GlossTrace-V4.1-Champion-0.9B",
            DEFAULT_CACHE_DIR / "GlossTrace-V4.1-Champion-0.9B",
        ])
        for c in candidates:
            if c.is_dir() and (c / "config.json").is_file():
                return str(c.resolve()), True

    hub_choice = (hub or os.environ.get("GLOSSTRACE_HUB", "auto")).strip().lower()
    repo_id = str(model_path_or_id).strip() if model_path_or_id else DEFAULT_REPO_ID.strip()

    # Explicit ModelScope source (defaults to official snowfallingQWQ/GlossTrace-V4.1-Champion-0.9B)
    if hub_choice in ("modelscope", "ms"):
        ms_id = repo_id or DEFAULT_MODELSCOPE_ID
        try:
            from modelscope import snapshot_download
            print(f"[GlossTrace] 正在从 ModelScope 魔搭满速下载模型 {ms_id} ...", flush=True)
            local_dir = snapshot_download(ms_id)
            return str(local_dir), True
        except ImportError as exc:
            raise RuntimeError(
                "已指定 ModelScope 源但未安装 modelscope，请先执行 `pip install modelscope`，"
                "或使用默认 GitHub Release (`--hub github`)。"
            ) from exc

    if repo_id and hub_choice == "huggingface":
        return repo_id, False

    # Auto mode: prefer ModelScope (CN full-speed) when installed, then seamlessly fall back to GitHub Release v1.0.0
    if allow_download:
        if hub_choice == "auto":
            try:
                from modelscope import snapshot_download
                ms_id = repo_id or DEFAULT_MODELSCOPE_ID
                print(f"[GlossTrace] 检测到已安装 ModelScope，优先从魔搭国内高速源拉取 {ms_id} ...", flush=True)
                local_dir = snapshot_download(ms_id)
                return str(local_dir), True
            except ImportError:
                pass
            except Exception as exc:
                print(f"[GlossTrace] 魔搭拉取异常（{exc}），自动回退至 GitHub Release v1.0.0 ...", flush=True)
        downloaded_dir = _download_from_github_release(DEFAULT_RELEASE_BASE, DEFAULT_CACHE_DIR)
        return str(downloaded_dir.resolve()), True

    return DEFAULT_MODELSCOPE_ID if hub_choice in ("modelscope", "ms") else DEFAULT_RELEASE_URL, False


def _split_3_strips_vertical(im: Image.Image) -> List[Image.Image]:
    """Non-EOS safety fallback: split a wide/dense page into 3 right-to-left vertical strips."""
    w, h = im.size
    gray = np.asarray(im.convert("L"), dtype=np.float32)
    ink = 255.0 - gray
    col_profile = ink[int(h * 0.1) : int(h * 0.9), :].mean(axis=0)
    cuts = []
    for frac in (1 / 3, 2 / 3):
        c0 = max(0, int(w * (frac - 0.06)))
        c1 = min(w - 1, int(w * (frac + 0.06)))
        best_x = c0 + int(np.argmin(col_profile[c0 : max(c0 + 1, c1)]))
        cuts.append(best_x)
    x1, x2 = sorted(cuts)
    pad = max(8, int(w * 0.015))
    return [
        im.crop((max(0, x2 - pad), 0, w, h)),
        im.crop((max(0, x1 - pad), 0, min(w, x2 + pad), h)),
        im.crop((0, 0, min(w, x1 + pad), h)),
    ]


def run_environment_doctor(model_path_or_id: Optional[str] = None) -> Dict[str, Any]:
    """Collect cross-platform diagnostics for Windows / macOS / Linux troubleshooting."""
    import transformers

    dev, dtype, label = detect_best_device("auto")
    info: Dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "selected_device": dev,
        "selected_dtype": str(dtype).replace("torch.", ""),
        "device_label": label,
        "cuda_available": torch.cuda.is_available(),
        "cuda_bf16_supported": bool(torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)()),
        "mps_available": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
        "opencc_available": _CC_T2S is not None,
    }
    try:
        import importlib.metadata
        import pypdfium2
        info["pypdfium2_available"] = True
        try:
            info["pypdfium2_version"] = importlib.metadata.version("pypdfium2")
        except Exception:
            info["pypdfium2_version"] = getattr(pypdfium2, "__version__", "installed")
    except Exception:
        info["pypdfium2_available"] = False

    try:
        import modelscope
        info["modelscope_available"] = True
    except Exception:
        info["modelscope_available"] = False

    resolved, is_local = resolve_model_source(model_path_or_id, hub="github", allow_download=False)
    info["model_resolved"] = resolved
    info["model_found_locally"] = is_local
    info["official_release_url"] = DEFAULT_RELEASE_URL
    return info


class GlossTraceOCR:
    """High-level cross-platform Ancient Chinese Vertical OCR engine."""

    def __init__(
        self,
        model_path_or_id: Optional[Union[str, pathlib.Path]] = None,
        device: str = "auto",
        hub: str = "auto",
        max_edge: int = DEFAULT_MAX_EDGE,
        min_edge: int = DEFAULT_MIN_EDGE,
    ):
        self.model_spec = model_path_or_id
        self.preferred_device = device
        self.hub = hub
        self.max_edge = max_edge
        self.min_edge = min_edge

        self._lock = threading.Lock()
        self.device_str, self.dtype, self.device_label = detect_best_device(device)
        self.proc = None
        self.model = None
        self.resolved_source: Optional[str] = None
        self.load_sec: Optional[float] = None
        self.load_vram_gb: float = 0.0
        self._grounding_lora_dir: Optional[pathlib.Path] = None
        self._peft_loaded: bool = False

    def ensure_loaded(self) -> None:
        if self.model is not None:
            return
        with self._lock:
            if self.model is not None:
                return
            t0 = time.time()
            src, local_only = resolve_model_source(self.model_spec, hub=self.hub)
            self.resolved_source = src
            if self.device_str == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

            self.proc = AutoProcessor.from_pretrained(
                src, local_files_only=local_only, trust_remote_code=False
            )
            load_kw = dict(
                dtype=self.dtype,
                local_files_only=local_only,
                trust_remote_code=False,
            )
            try:
                model = AutoModelForImageTextToText.from_pretrained(
                    src, attn_implementation="sdpa", **load_kw
                )
            except Exception:
                # Safe fallback for older PyTorch / non-SDPA backends
                model = AutoModelForImageTextToText.from_pretrained(
                    src, attn_implementation="eager", **load_kw
                )

            self.model = model.to(self.device_str).eval()
            self.load_sec = round(time.time() - t0, 2)
            self.load_vram_gb = (
                round(torch.cuda.max_memory_allocated() / (1024**3), 3)
                if self.device_str == "cuda"
                else 0.0
            )

    def _chars_from_steps(
        self,
        steps: List[Tuple[int, int]],
        scores: Any,
        topk: int = 3,
    ) -> List[Dict[str, Any]]:
        """Decode (score_index, token_id) steps into per-char confidence records.

        Shared by plain-text mode (all generated tokens) and bbox mode (the
        text tokens of one LOC line), so both report identical conf/alts.
        Multi-byte characters split across tokens are buffered until they
        decode cleanly; their confidence is the joint token probability.
        """
        tok = self.proc.tokenizer
        eos_id = tok.eos_token_id
        chars: List[Dict[str, Any]] = []
        buf: List[Tuple[int, int]] = []

        def flush_buf(force: bool = False):
            nonlocal buf
            if not buf:
                return
            buf_ids = [tid for _, tid in buf]
            buf_steps = [step for step, _ in buf]
            decoded = tok.decode(buf_ids, skip_special_tokens=True)
            if ("\ufffd" in decoded) and not force:
                return
            piece_clean = clean_display_text(decoded.replace("\ufffd", ""))
            if piece_clean:
                joint_prob = 1.0
                worst_step = buf_steps[0]
                worst_p = 2.0
                for s_i, t_i in buf:
                    logits = scores[s_i][0].float()
                    probs = torch.softmax(logits, dim=-1)
                    p_here = float(probs[t_i].item())
                    joint_prob *= p_here
                    if p_here < worst_p:
                        worst_p = p_here
                        worst_step = s_i

                alts: List[Dict[str, Any]] = []
                if len(buf_ids) == 1:
                    probs = torch.softmax(scores[worst_step][0].float(), dim=-1)
                    top_p, top_i = torch.topk(probs, k=min(topk + 6, probs.shape[-1]))
                    for p_val, i_val in zip(top_p.tolist(), top_i.tolist()):
                        if i_val == eos_id:
                            continue
                        alt_raw = tok.decode([i_val], skip_special_tokens=True)
                        if "\ufffd" in alt_raw:
                            continue
                        alt_txt = clean_display_text(alt_raw)
                        if not alt_txt or len(alt_txt) > 3:
                            continue
                        if not any(a["ch"] == alt_txt for a in alts):
                            alts.append({"ch": alt_txt, "prob": round(p_val, 4)})
                        if len(alts) >= topk:
                            break
                else:
                    prefix_ids = buf_ids[:-1]
                    probs = torch.softmax(scores[buf_steps[-1]][0].float(), dim=-1)
                    top_p, top_i = torch.topk(probs, k=min(topk + 8, probs.shape[-1]))
                    prefix_prob = joint_prob / max(1e-9, float(probs[buf_ids[-1]].item()))
                    for p_val, i_val in zip(top_p.tolist(), top_i.tolist()):
                        if i_val == eos_id:
                            continue
                        cand_raw = tok.decode(prefix_ids + [i_val], skip_special_tokens=True)
                        if "\ufffd" in cand_raw:
                            continue
                        alt_txt = clean_display_text(cand_raw)
                        if not alt_txt or len(alt_txt) > 3:
                            continue
                        if not any(a["ch"] == alt_txt for a in alts):
                            alts.append({"ch": alt_txt, "prob": round(min(1.0, prefix_prob * p_val), 4)})
                        if len(alts) >= topk:
                            break

                for ch in piece_clean:
                    c_alts = alts if alts else [{"ch": ch, "prob": round(joint_prob, 4)}]
                    chars.append({"ch": ch, "conf": round(joint_prob, 4), "alts": c_alts})
            buf = []

        for step in steps:
            buf.append(step)
            flush_buf(force=False)
        flush_buf(force=True)
        return chars

    @torch.inference_mode()
    def _infer_one(
        self,
        im: Image.Image,
        max_new_tokens: int = 2048,
        topk: int = 3,
        max_edge: Optional[int] = None,
        return_char_details: bool = True,
    ) -> Dict[str, Any]:
        eff_max = max_edge or self.max_edge
        kw = {"images_kwargs": {"size": {"shortest_edge": self.min_edge, "longest_edge": eff_max}}}
        msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": "OCR:"}]}]
        device = next(self.model.parameters()).device
        batch = self.proc.apply_chat_template(
            msgs,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs=kw,
        ).to(device)
        if "pixel_values" in batch and device.type in ("cuda", "mps"):
            batch["pixel_values"] = batch["pixel_values"].to(self.dtype)
        cut = batch["input_ids"].shape[-1]

        if device.type == "cuda":
            ctx = torch.autocast("cuda", dtype=self.dtype)
        elif device.type == "mps":
            ctx = torch.autocast("mps", dtype=self.dtype)
        else:
            ctx = torch.no_grad()

        with ctx:
            gen = self.model.generate(
                **batch,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                return_dict_in_generate=True,
                output_scores=return_char_details,
            )

        seq = gen.sequences[0, cut:]
        eos_id = self.proc.tokenizer.eos_token_id
        eos = bool(len(seq) > 0 and int(seq[-1]) == eos_id)
        tok = self.proc.tokenizer

        valid_ids: List[int] = []
        for tid_t in seq:
            tid = int(tid_t)
            if tid == eos_id:
                break
            valid_ids.append(tid)

        raw_full_with_nl = tok.decode(valid_ids, skip_special_tokens=True).replace("\\n", "\n").replace("\r\n", "\n")
        native_lines = [clean_display_text(seg) for seg in raw_full_with_nl.split("\n") if clean_display_text(seg)]
        full_decoded = clean_display_text(raw_full_with_nl)

        if not return_char_details:
            return {"text": full_decoded, "chars": [], "eos": eos, "native_lines": native_lines}

        chars = self._chars_from_steps(list(enumerate(valid_ids)), gen.scores, topk=topk)

        text = "".join(c["ch"] for c in chars)
        if text != full_decoded:
            text = full_decoded
        return {"text": text, "chars": chars, "eos": eos, "native_lines": native_lines}

    def recognize(
        self,
        image: Union[str, pathlib.Path, bytes, Image.Image],
        simplified: bool = False,
        return_char_details: bool = True,
        suspect_ratio: float = 0.05,
        conf_floor: float = 0.72,
    ) -> Dict[str, Any]:
        """Recognize an ancient Chinese vertical book page from file path, bytes, or PIL.Image."""
        from contextlib import nullcontext

        self.ensure_loaded()
        im = normalize_ancient_image(image)
        with self._lock:
            adapter_ctx = (
                self.model.disable_adapter()
                if self._peft_loaded and hasattr(self.model, "disable_adapter")
                else nullcontext()
            )
            with adapter_ctx:
                t0 = time.time()
                if self.device_str == "cuda":
                    torch.cuda.reset_peak_memory_stats()

                oom_retried = False
                try:
                    res = self._infer_one(im, max_new_tokens=2048, return_char_details=return_char_details)
                except torch.cuda.OutOfMemoryError:
                    oom_retried = True
                    gc.collect()
                    torch.cuda.empty_cache()
                    res = self._infer_one(
                        im,
                        max_new_tokens=1536,
                        max_edge=int(self.max_edge * 0.70),
                        return_char_details=return_char_details,
                    )

                rescued = False
                if not res["eos"]:
                    strips = _split_3_strips_vertical(im)
                    merged_chars: List[Dict[str, Any]] = []
                    merged_parts: List[str] = []
                    merged_lines: List[str] = []
                    all_eos = True
                    for s_im in strips:
                        sr = self._infer_one(s_im, max_new_tokens=1024, return_char_details=return_char_details)
                        merged_chars.extend(sr["chars"])
                        merged_parts.append(sr["text"])
                        merged_lines.extend(sr.get("native_lines", []))
                        all_eos = all_eos and sr["eos"]
                    res = {
                        "text": "".join(merged_parts),
                        "chars": merged_chars,
                        "eos": all_eos,
                        "native_lines": merged_lines,
                    }
                    rescued = True

                elapsed = round(time.time() - t0, 2)
                peak_vram = _get_peak_vram_gb(self.device_str)

        chars = res["chars"]
        avg_conf, suspect_count = annotate_suspects(
            chars, suspect_ratio=suspect_ratio, conf_floor=conf_floor
        )

        diplomatic = res["text"]
        native_lines = res.get("native_lines", [])
        # `text` stays a single merged paragraph for backward compatibility
        # (char_count / chars alignment); text_with_lines keeps the column
        # structure so plain-text callers need not enable --bbox for it.
        diplomatic_with_lines = "\n".join(native_lines) if native_lines else diplomatic
        out: Dict[str, Any] = {
            "text": to_simplified(diplomatic) if simplified else diplomatic,
            "text_with_lines": (
                to_simplified(diplomatic_with_lines) if simplified else diplomatic_with_lines
            ),
            "diplomatic_text": diplomatic,
            "native_lines": native_lines,
            "stats": {
                "char_count": len(diplomatic),
                "avg_conf": avg_conf,
                "suspect_count": suspect_count,
                "eos": res["eos"],
                "rescued_non_eos": rescued,
                "oom_retried": oom_retried,
                "elapsed_sec": elapsed,
                "peak_vram_gb": peak_vram,
                "device": self.device_label,
                "image_size": list(im.size),
            },
        }
        if simplified:
            out["simplified_text"] = out["text"]
        if return_char_details:
            out["chars"] = chars
        return out

    def ensure_grounding_loaded(
        self,
        grounding_lora: Optional[Union[str, pathlib.Path]] = None,
        hub: Optional[str] = None,
    ) -> pathlib.Path:
        """Lazily attach the optional v2.0 native <|LOC_k|> Grounding LoRA adapter.

        hub defaults to the engine's own hub choice, so `--hub auto` fetches
        the LoRA from ModelScope just like the base weights.
        """
        self.ensure_loaded()
        from .grounding import resolve_grounding_lora

        lora_dir = resolve_grounding_lora(grounding_lora, hub=hub or self.hub)
        with self._lock:
            if self._peft_loaded and self._grounding_lora_dir == lora_dir:
                return lora_dir
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise RuntimeError(
                    "启用 `--bbox` 原生行坐标模式需要安装可选依赖 peft：`pip install -r requirements-grounding.txt`"
                ) from exc
            base = self.model.unload() if self._peft_loaded and hasattr(self.model, "unload") else self.model
            self.model = PeftModel.from_pretrained(base, str(lora_dir)).to(self.device_str).eval()
            self._grounding_lora_dir = lora_dir
            self._peft_loaded = True
            return lora_dir

    @torch.inference_mode()
    def recognize_with_bbox(
        self,
        image: Union[str, pathlib.Path, bytes, Image.Image],
        grounding_lora: Optional[Union[str, pathlib.Path]] = None,
        simplified: bool = False,
        max_new_tokens: int = 3072,
        return_char_details: bool = True,
        suspect_ratio: float = 0.05,
        conf_floor: float = 0.72,
    ) -> Dict[str, Any]:
        """Single-pass v2.0 native 1:1 `<|LOC_k|>` line-box + text recognition (zero external YOLO).

        With return_char_details (default), the same generation also yields
        per-character confidences: top-level `chars` in the same shape as
        recognize(), each tagged with line_index, plus char_start/char_end
        and per-line avg_conf/suspect_count on every line. No second pass
        over the page is needed to get both coordinates and suspect marks.
        """
        from .grounding import parse_loc_lines

        lora_dir = self.ensure_grounding_loaded(grounding_lora)
        im = normalize_ancient_image(image)
        W, H = im.size
        with self._lock:
            t0 = time.time()
            if self.device_str == "cuda":
                torch.cuda.reset_peak_memory_stats()

            kw = {"images_kwargs": {"size": {"shortest_edge": self.min_edge, "longest_edge": self.max_edge}}}
            msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": "OCR_BBOX:"}]}]
            device = next(self.model.parameters()).device
            batch = self.proc.apply_chat_template(
                msgs,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                processor_kwargs=kw,
            ).to(device)
            if "pixel_values" in batch and device.type in ("cuda", "mps"):
                batch["pixel_values"] = batch["pixel_values"].to(self.dtype)
            cut = batch["input_ids"].shape[-1]

            if device.type == "cuda":
                ctx = torch.autocast("cuda", dtype=self.dtype)
            elif device.type == "mps":
                ctx = torch.autocast("mps", dtype=self.dtype)
            else:
                ctx = torch.no_grad()

            with ctx:
                gen = self.model.generate(
                    **batch,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    return_dict_in_generate=True,
                    output_scores=return_char_details,
                )

            seq = gen.sequences[0, cut:].tolist()
            eos_id = self.proc.tokenizer.eos_token_id
            eos = bool(len(seq) > 0 and int(seq[-1]) == eos_id)
            raw_txt = self.proc.tokenizer.decode(seq, skip_special_tokens=False)
            eos_s = self.proc.tokenizer.eos_token or ""
            if eos_s and raw_txt.endswith(eos_s):
                raw_txt = raw_txt[:-len(eos_s)]

            lines = parse_loc_lines(raw_txt, W, H)

            chars: List[Dict[str, Any]] = []
            avg_conf = 0.0
            suspect_count = 0
            if return_char_details:
                # Split generated steps into one text segment per LOC group.
                # LOC tokens are single special tokens (<|LOC_k|>), so token
                # strings identify group boundaries exactly; scores stay
                # indexed by generation step.
                tok = self.proc.tokenizer
                token_strs = tok.convert_ids_to_tokens(seq)
                segments: List[List[Tuple[int, int]]] = []
                current: Optional[List[Tuple[int, int]]] = None
                loc_run = 0
                for step_idx, (tid, tstr) in enumerate(zip(seq, token_strs)):
                    if tid == eos_id:
                        break
                    if tstr is not None and _LOC_TOKEN_RE.fullmatch(tstr):
                        if loc_run == 0:
                            current = []
                            segments.append(current)
                        loc_run += 1
                        continue
                    loc_run = 0
                    if current is not None:
                        current.append((step_idx, tid))
                for ln in lines:
                    src = ln.get("source_index", ln["index"])
                    steps = segments[src] if 0 <= src < len(segments) else []
                    line_chars = self._chars_from_steps(steps, gen.scores)
                    ln["char_start"] = len(chars)
                    for c in line_chars:
                        c["line_index"] = ln["index"]
                    chars.extend(line_chars)
                    ln["char_end"] = len(chars)
                avg_conf, suspect_count = annotate_suspects(
                    chars, suspect_ratio=suspect_ratio, conf_floor=conf_floor
                )
                for ln in lines:
                    line_chars = chars[ln["char_start"]:ln["char_end"]]
                    cjk = [c for c in line_chars if c.get("is_cjk")]
                    ln["avg_conf"] = (
                        round(sum(c["conf"] for c in cjk) / len(cjk), 4) if cjk else 0.0
                    )
                    ln["suspect_count"] = sum(1 for c in line_chars if c.get("suspect"))

            if simplified:
                for ln in lines:
                    ln["diplomatic_text"] = ln["text"]
                    ln["text"] = to_simplified(ln["text"])
            diplomatic = "".join(ln.get("diplomatic_text", ln["text"]) for ln in lines)
            text_out = to_simplified(diplomatic) if simplified else diplomatic
            native_lines = [ln["text"] for ln in lines]
            diplomatic_with_lines = "\n".join(
                ln.get("diplomatic_text", ln["text"]) for ln in lines
            )

            elapsed = round(time.time() - t0, 2)
            peak_vram = _get_peak_vram_gb(self.device_str)

        out: Dict[str, Any] = {
            "text": text_out,
            "text_with_lines": (
                to_simplified(diplomatic_with_lines) if simplified else diplomatic_with_lines
            ),
            "diplomatic_text": diplomatic,
            "native_lines": native_lines,
            "lines": lines,
            "stats": {
                "char_count": len(diplomatic),
                "line_count": len(lines),
                "avg_conf": avg_conf,
                "suspect_count": suspect_count,
                "eos": eos,
                "rescued_non_eos": False,
                "oom_retried": False,
                "elapsed_sec": elapsed,
                "peak_vram_gb": peak_vram,
                "device": self.device_label,
                "image_size": [W, H],
                "grounding_lora": lora_dir.name,
            },
        }
        if simplified:
            out["simplified_text"] = text_out
        if return_char_details:
            out["chars"] = chars
        return out
