#!/usr/bin/env python3
"""Hybrid lossless line/column coordinate detector for GlossTrace-OCR.

Combines:
  1) YOLO11s_v3 textline detector (18.3 MB, best cross-book generalization: 98.30% F1 vs TongGu 5/5)
  2) OpenCV frame-line-masked ink refinement (strips horizontal/vertical woodblock border lines first,
     then safely extends box bottom/top to rescue clipped chars like '戰國'/'今'/'鯨'/'曾曰' WITHOUT
     ever bleeding onto black book borders!)
  3) Nested duplicate-box suppression + physical column clustering (RTL columns, top-to-bottom within col)
  4) Read-only by default: NEVER reorders or overwrites whole-page OCR text.
"""
from __future__ import annotations

import os
import pathlib
import threading
import time
from typing import Any, Dict, List, Optional, Union

import numpy as np
from PIL import Image

from .engine import DEFAULT_CACHE_DIR, _download_file_with_retry, normalize_ancient_image

DEFAULT_LAYOUT_RELEASE_BASE = os.environ.get(
    "GLOSSTRACE_LAYOUT_RELEASE_BASE",
    "https://github.com/qikasnowman/GlossTrace-OCR/releases/download/v1.1.0",
)
DEFAULT_LAYOUT_CACHE_DIR = DEFAULT_CACHE_DIR / "layout_weights"
PRIMARY_RELEASE_WEIGHT = "layout_yolo11s_v9_main.pt"
SECONDARY_RELEASE_WEIGHT = "layout_yolo11s_v7_sec.pt"
SINGLE_FAST_RELEASE_WEIGHT = "layout_yolo11s_v7_single.pt"

_PKG_WEIGHTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "weights"

DEFAULT_LAYOUT_CANDIDATES = [
    _PKG_WEIGHTS_DIR / PRIMARY_RELEASE_WEIGHT,
    DEFAULT_LAYOUT_CACHE_DIR / PRIMARY_RELEASE_WEIGHT,
    _PKG_WEIGHTS_DIR / "layout_yolo11s_v8_nomosaic.pt",
    _PKG_WEIGHTS_DIR / "layout_yolo11s_v3.pt",
    _PKG_WEIGHTS_DIR / SINGLE_FAST_RELEASE_WEIGHT,
    DEFAULT_LAYOUT_CACHE_DIR / SINGLE_FAST_RELEASE_WEIGHT,
]

DEFAULT_SINGLE_FAST_CANDIDATES = [
    _PKG_WEIGHTS_DIR / SINGLE_FAST_RELEASE_WEIGHT,
    DEFAULT_LAYOUT_CACHE_DIR / SINGLE_FAST_RELEASE_WEIGHT,
    *DEFAULT_LAYOUT_CANDIDATES,
]

DEFAULT_SECONDARY_CANDIDATES = [
    _PKG_WEIGHTS_DIR / SECONDARY_RELEASE_WEIGHT,
    DEFAULT_LAYOUT_CACHE_DIR / SECONDARY_RELEASE_WEIGHT,
    _PKG_WEIGHTS_DIR / "layout_yolo11s_v5.pt",
]


def _try_auto_download_layout_weight(filename: str) -> Optional[pathlib.Path]:
    """Download a layout weight from GitHub Release v1.1.0 into ~/.cache/glosstrace_ocr/layout_weights."""
    if os.environ.get("GLOSSTRACE_OFFLINE", "").strip() in ("1", "true", "yes"):
        return None
    dst = DEFAULT_LAYOUT_CACHE_DIR / filename
    if dst.is_file() and dst.stat().st_size > 1024 * 1024:
        return dst
    DEFAULT_LAYOUT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    url = f"{DEFAULT_LAYOUT_RELEASE_BASE.rstrip('/')}/{filename}"
    try:
        print(f"[GlossTrace] 本地未找到 {filename}，正在从官方 Release 自动下载...", flush=True)
        _download_file_with_retry(url, dst, label=filename)
        if dst.is_file() and dst.stat().st_size > 1024 * 1024:
            return dst
    except Exception as exc:
        print(f"[GlossTrace] 自动下载 {filename} 失败（{exc}），可手动放置到 {dst}", flush=True)
    return None


def _resolve_secondary_weights(
    secondary_weights_path: Optional[Union[str, pathlib.Path]] = None,
    primary_path: Optional[pathlib.Path] = None,
    allow_download: bool = False,
) -> Optional[pathlib.Path]:
    if secondary_weights_path:
        p = pathlib.Path(secondary_weights_path).expanduser().resolve()
        if p.exists():
            return p
        raise FileNotFoundError(f"找不到指定的辅助版面检测权重：{p}")
    for cand in DEFAULT_SECONDARY_CANDIDATES:
        if cand.exists() and (primary_path is None or cand.resolve() != primary_path.resolve()):
            return cand
    if allow_download:
        dl = _try_auto_download_layout_weight(SECONDARY_RELEASE_WEIGHT)
        if dl is not None and (primary_path is None or dl.resolve() != primary_path.resolve()):
            return dl
    return None


def _box_iou(a: List[float], b: List[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (aa + ab - inter)


def _wbf_asym_fuse(
    box_lists: List[List[List[float]]],
    weights: List[float],
    iou_thr: float = 0.55,
    skip_thr: float = 0.12,
    final_conf: float = 0.35,
    y2_max_alpha: float = 1.0,
) -> List[List[float]]:
    """Asymmetric Weighted Boxes Fusion tuned for classical vertical textlines.

    - x1, y1, x2 use confidence-weighted mean for sharp column alignment.
    - y2 blends toward the cluster max bottom edge (capped at +1.5 * box_width)
      so clipped bottom gloss characters ('古今'/'海之鯨'/'何曾曰') are rescued
      without merging adjacent columns or crossing woodblock borders.
    """
    total_w = max(1e-6, sum(weights))
    all_boxes: List[List[float]] = []
    for boxes, w in zip(box_lists, weights):
        for b in boxes:
            if b[4] >= skip_thr:
                all_boxes.append([b[0], b[1], b[2], b[3], b[4] * w])
    all_boxes.sort(key=lambda x: -x[4])

    clusters: List[Dict[str, Any]] = []
    for x1, y1, x2, y2, ws in all_boxes:
        best_idx = -1
        best_iou = iou_thr
        for ci, cl in enumerate(clusters):
            v = _box_iou([x1, y1, x2, y2], cl["rep"])
            if v >= best_iou:
                best_iou = v
                best_idx = ci
        if best_idx < 0:
            clusters.append({"rep": [x1, y1, x2, y2], "members": [(x1, y1, x2, y2, ws)]})
        else:
            cl = clusters[best_idx]
            cl["members"].append((x1, y1, x2, y2, ws))
            sw = sum(m[4] for m in cl["members"])
            cl["rep"] = [
                sum(m[0] * m[4] for m in cl["members"]) / sw,
                sum(m[1] * m[4] for m in cl["members"]) / sw,
                sum(m[2] * m[4] for m in cl["members"]) / sw,
                sum(m[3] * m[4] for m in cl["members"]) / sw,
            ]

    out: List[List[float]] = []
    for cl in clusters:
        score = sum(m[4] for m in cl["members"]) / total_w
        if score >= final_conf:
            x1, y1, x2, y2 = cl["rep"]
            if y2_max_alpha > 0.0 and len(cl["members"]) > 1:
                bw = max(8.0, x2 - x1)
                max_y2 = max(m[3] for m in cl["members"])
                if max_y2 > y2 and (max_y2 - y2) <= bw * 1.5:
                    y2 = y2 + y2_max_alpha * (max_y2 - y2)
            out.append([x1, y1, x2, y2, score])
    return out


def _resolve_layout_weights(
    weights_path: Optional[Union[str, pathlib.Path]] = None,
    prefer_single_fast: bool = False,
    allow_download: bool = True,
) -> pathlib.Path:
    if weights_path:
        p = pathlib.Path(weights_path).expanduser().resolve()
        if p.exists():
            return p
        raise FileNotFoundError(f"找不到指定的版面检测权重：{p}")
    cands = DEFAULT_SINGLE_FAST_CANDIDATES if prefer_single_fast else DEFAULT_LAYOUT_CANDIDATES
    for cand in cands:
        if cand.exists():
            return cand
    if allow_download:
        target_name = SINGLE_FAST_RELEASE_WEIGHT if prefer_single_fast else PRIMARY_RELEASE_WEIGHT
        dl = _try_auto_download_layout_weight(target_name)
        if dl is not None:
            return dl
    raise FileNotFoundError(
        f"未找到版面行检测权重（{PRIMARY_RELEASE_WEIGHT}）。"
        "请联网自动下载，或通过 `--layout-model <best.pt>` 指定本地权重路径。"
    )


def _suppress_nested(boxes: List[List[float]], ios_thr: float = 0.70) -> List[List[float]]:
    if len(boxes) <= 1:
        return boxes
    order = sorted(
        range(len(boxes)),
        key=lambda i: ((boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1]), boxes[i][4]),
        reverse=True,
    )
    kept: List[List[float]] = []
    for idx in order:
        cand = boxes[idx]
        ac = max(1.0, (cand[2] - cand[0]) * (cand[3] - cand[1]))
        is_nested = False
        for k in kept:
            ix1, iy1 = max(cand[0], k[0]), max(cand[1], k[1])
            ix2, iy2 = min(cand[2], k[2]), min(cand[3], k[3])
            if ix2 > ix1 and iy2 > iy1:
                if ((ix2 - ix1) * (iy2 - iy1) / ac) >= ios_thr:
                    is_nested = True
                    break
        if not is_nested:
            kept.append(cand)
    return kept


def _sort_classical_reading_order(boxes: List[List[float]]) -> List[List[float]]:
    """Cluster boxes into physical vertical columns (RTL), then sort top-to-bottom within each column."""
    if len(boxes) <= 1:
        return boxes
    widths = sorted(b[2] - b[0] for b in boxes)
    med_w = max(8.0, widths[len(widths) // 2])
    col_tol = med_w * 0.55

    by_cx_desc = sorted(boxes, key=lambda b: -((b[0] + b[2]) * 0.5))
    columns: List[Dict[str, Any]] = []
    for b in by_cx_desc:
        cx = (b[0] + b[2]) * 0.5
        best_col = None
        best_dist = col_tol
        for col in columns:
            d = abs(cx - col["cx"])
            if d <= best_dist:
                best_dist = d
                best_col = col
        if best_col is None:
            columns.append({"cx": cx, "boxes": [b]})
        else:
            best_col["boxes"].append(b)
            bs = best_col["boxes"]
            best_col["cx"] = sum((x[0] + x[2]) * 0.5 for x in bs) / len(bs)

    columns.sort(key=lambda c: -c["cx"])
    ordered: List[List[float]] = []
    for col in columns:
        col["boxes"].sort(key=lambda b: (b[1], -((b[0] + b[2]) * 0.5)))
        ordered.extend(col["boxes"])
    return ordered


def _hybrid_opencv_refine(boxes: List[List[float]], im: Image.Image) -> List[List[float]]:
    """Hybrid OpenCV refinement:
      - Removes long horizontal/vertical woodblock border lines & ruling lines FIRST via morph opening
      - Detects bottom horizontal woodblock frame line inside each column x-span as a HARD stop
      - Safely extends clipped box bottoms/tops to wrap missed chars ('戰國'/'今'/'鯨'/'曾曰')
        without EVER crossing the black frame border or invading neighbor boxes.
    """
    if not boxes:
        return boxes
    gray = np.asarray(im.convert("L"), dtype=np.uint8)
    H, W = gray.shape[:2]

    try:
        import cv2
        # Adaptive ink mask handles uneven lighting & aged yellowed paper cleanly
        bin_inv = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 14
        )
        # Detect long horizontal border lines (stop barriers!) and vertical ruling lines
        hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, W // 14), 1))
        vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(50, H // 12)))
        h_lines = cv2.morphologyEx(bin_inv, cv2.MORPH_OPEN, hk)
        v_lines = cv2.morphologyEx(bin_inv, cv2.MORPH_OPEN, vk)
        borders = cv2.dilate(cv2.bitwise_or(h_lines, v_lines), np.ones((3, 3), np.uint8), iterations=1)
        # Clean character-only ink mask (no frame lines, no tiny speckles)
        char_ink = cv2.bitwise_and(bin_inv, cv2.bitwise_not(borders))
        ink = (char_ink > 0).astype(np.uint8)
        h_barrier = (cv2.dilate(h_lines, np.ones((3, 1), np.uint8), iterations=1) > 0)
    except Exception:
        # Pure numpy fallback if OpenCV is unavailable
        bg = float(np.percentile(gray, 82))
        ink = (gray < max(60.0, bg - 42.0)).astype(np.uint8)
        h_barrier = np.zeros((H, W), dtype=bool)

    out: List[List[float]] = [list(b) for b in boxes]
    for i, b in enumerate(out):
        x1, y1, x2, y2, _ = b
        bw = max(8.0, x2 - x1)
        px1 = int(max(0, round(x1 + bw * 0.14)))
        px2 = int(min(W, round(x2 - bw * 0.14)))
        if px2 - px1 < 4:
            continue

        # Hard floor/ceiling from neighbor boxes sharing horizontal span
        max_y2 = float(H)
        min_y1 = 0.0
        for j, ob in enumerate(out):
            if i == j:
                continue
            ov_x = min(x2, ob[2]) - max(x1, ob[0])
            if ov_x > bw * 0.30:
                if ob[1] >= y2 - 12:
                    max_y2 = min(max_y2, ob[1] - 2.0)
                if ob[3] <= y1 + 12:
                    min_y1 = max(min_y1, ob[3] + 2.0)

        # Also stop at any detected horizontal woodblock border line below y2 / above y1
        sy = int(round(y2))
        lim_down = int(min(max_y2, sy + int(max(30, round(bw * 4.5)))))
        if lim_down > sy:
            b_slice = h_barrier[sy:lim_down, px1:px2]
            b_hits = np.where(b_slice.mean(axis=1) > 0.35)[0]
            if len(b_hits) > 0:
                max_y2 = min(max_y2, float(sy + int(b_hits[0]) - 2))

        row_thr = max(2, int((px2 - px1) * 0.08))
        max_gap = int(max(10, round(bw * 0.65)))

        # Extend downward to wrap clipped bottom chars ('戰國', '今', '鯨', '曾曰')
        last_ink = sy
        gap = 0
        for yy in range(sy, max(sy, int(max_y2))):
            if int(ink[yy, px1:px2].sum()) >= row_thr:
                last_ink = yy + 1
                gap = 0
            else:
                gap += 1
                if gap > max_gap:
                    break
        if last_ink > sy + 4:
            b[3] = min(max_y2, float(last_ink + 4))

        # Slight upward safety extension (max 2.0 * width)
        st = int(round(y1))
        lim_up = int(max(min_y1, st - int(bw * 2.0)))
        if st > lim_up:
            b_up = h_barrier[lim_up:st, px1:px2]
            b_hits_u = np.where(b_up.mean(axis=1) > 0.35)[0]
            if len(b_hits_u) > 0:
                min_y1 = max(min_y1, float(lim_up + int(b_hits_u[-1]) + 2))
        first_ink = st
        gap = 0
        for yy in range(st - 1, max(int(min_y1), lim_up) - 1, -1):
            if int(ink[yy, px1:px2].sum()) >= row_thr:
                first_ink = yy
                gap = 0
            else:
                gap += 1
                if gap > max_gap:
                    break
        if first_ink < st - 4:
            b[1] = max(min_y1, float(first_ink - 4))

    return out


class GlossTraceLayoutDetector:
    """Thread-safe lazy loader for GlossTrace lightweight classical textline localization.

    When both `layout_yolo11s_v3.pt` and `layout_yolo11s_v5.pt` are present locally and
    `ensemble=True`, automatically runs Asymmetric WBF (`v3 + v3_TTA + v5`) tuned for
    classical vertical woodblock layouts (74p vs TongGu 5/5: holdout10=100%, test14=100%,
    unseen30=97.54%, mth20=97.03%, AVG=98.64%). Falls back cleanly to single-model mode
    if only one weight exists or when a custom `weights_path` is passed without secondary.
    """

    def __init__(
        self,
        weights_path: Optional[Union[str, pathlib.Path]] = None,
        secondary_weights_path: Optional[Union[str, pathlib.Path]] = None,
        imgsz: int = 1024,
        conf: float = 0.25,
        hybrid_opencv: bool = False,
        ensemble: Optional[bool] = None,
        use_tta: bool = True,
        wbf_iou: float = 0.55,
        wbf_conf: float = 0.35,
        y2_max_alpha: float = 1.0,
        device: Optional[str] = None,
    ):
        self.weights_path = _resolve_layout_weights(weights_path, prefer_single_fast=(ensemble is False or not use_tta))
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.hybrid_opencv = bool(hybrid_opencv)
        self.use_tta = bool(use_tta)
        self.wbf_iou = float(wbf_iou)
        self.wbf_conf = float(wbf_conf)
        self.y2_max_alpha = float(y2_max_alpha)
        dev = (device or "").strip().lower()
        self.device: Optional[str] = None if (not dev or dev == "auto") else dev
        # Auto-enable ensemble only when caller didn't explicitly pick a single custom weights_path
        if ensemble is None:
            auto_sec = None if weights_path else _resolve_secondary_weights(
                secondary_weights_path, self.weights_path, allow_download=True
            )
            self.secondary_weights_path = auto_sec
            self.ensemble = auto_sec is not None
            if not self.ensemble and not weights_path:
                self.weights_path = _resolve_layout_weights(None, prefer_single_fast=True)
        elif ensemble:
            self.secondary_weights_path = _resolve_secondary_weights(
                secondary_weights_path, self.weights_path, allow_download=True
            )
            self.ensemble = self.secondary_weights_path is not None
        else:
            self.secondary_weights_path = None
            self.ensemble = False
        self._model = None
        self._secondary_model = None
        self._lock = threading.Lock()

    def ensure_loaded(self) -> None:
        if self._model is not None and (not self.ensemble or self._secondary_model is not None):
            return
        with self._lock:
            if self._model is not None and (not self.ensemble or self._secondary_model is not None):
                return
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise RuntimeError(
                    "启用 `--layout` 需要安装可选依赖 ultralytics：`pip install ultralytics`"
                ) from exc
            if self._model is None:
                self._model = YOLO(str(self.weights_path))
            if self.ensemble and self.secondary_weights_path is not None and self._secondary_model is None:
                self._secondary_model = YOLO(str(self.secondary_weights_path))

    def _predict_raw(self, model: Any, im: Image.Image, W: int, H: int, conf: float, augment: bool = False) -> List[List[float]]:
        pred_kw: Dict[str, Any] = {
            "imgsz": self.imgsz,
            "conf": conf,
            "iou": 0.45,
            "max_det": 500,
            "augment": augment,
            "verbose": False,
        }
        if self.device is not None:
            pred_kw["device"] = self.device
        res = model.predict(im, **pred_kw)[0]
        raw: List[List[float]] = []
        if res.boxes is not None and len(res.boxes) > 0:
            for xyxy, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                x1, y1, x2, y2 = float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])
                x1, y1 = max(0.0, min(W, x1)), max(0.0, min(H, y1))
                x2, y2 = max(0.0, min(W, x2)), max(0.0, min(H, y2))
                if (x2 - x1) >= 6 and (y2 - y1) >= 12:
                    raw.append([x1, y1, x2, y2, float(c)])
        return raw

    def detect(self, image: Union[str, pathlib.Path, bytes, Image.Image]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self.ensure_loaded()
        im = normalize_ancient_image(image)
        W, H = im.size

        with self._lock:
            if self.ensemble and self._secondary_model is not None:
                p_main = self._predict_raw(self._model, im, W, H, conf=0.10, augment=False)
                p_sec = self._predict_raw(self._secondary_model, im, W, H, conf=0.10, augment=False)
                if self.use_tta:
                    p_tta = self._predict_raw(self._model, im, W, H, conf=0.10, augment=True)
                    raw = _wbf_asym_fuse(
                        [p_main, p_tta, p_sec],
                        [1.0, 1.0, 1.0],
                        iou_thr=self.wbf_iou,
                        skip_thr=0.12,
                        final_conf=self.wbf_conf,
                        y2_max_alpha=self.y2_max_alpha,
                    )
                    det_name = f"wbf_asym({self.weights_path.name}+tta+{self.secondary_weights_path.name})"
                else:
                    raw = _wbf_asym_fuse(
                        [p_main, p_sec],
                        [1.0, 1.0],
                        iou_thr=min(self.wbf_iou, 0.50),
                        skip_thr=0.12,
                        final_conf=self.wbf_conf,
                        y2_max_alpha=self.y2_max_alpha,
                    )
                    det_name = f"wbf_asym({self.weights_path.name}+{self.secondary_weights_path.name})"
            else:
                raw = self._predict_raw(self._model, im, W, H, conf=self.conf, augment=False)
                det_name = self.weights_path.name

        kept = _suppress_nested(raw)
        if self.hybrid_opencv:
            kept = _hybrid_opencv_refine(kept, im)
            det_name = f"{det_name}+opencv_hybrid"
        kept = _sort_classical_reading_order(kept)

        lines = []
        for idx, b in enumerate(kept):
            lines.append({
                "index": idx,
                "bbox": [round(b[0], 1), round(b[1], 1), round(b[2], 1), round(b[3], 1)],
                "bbox_norm": [round(b[0] / W, 4), round(b[1] / H, 4), round(b[2] / W, 4), round(b[3] / H, 4)],
                "conf": round(b[4], 4),
            })

        return {
            "ok": True,
            "detector": det_name,
            "image_size": [W, H],
            "line_count": len(lines),
            "lines": lines,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
