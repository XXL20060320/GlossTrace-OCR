#!/usr/bin/env python3
"""Zero-PyTorch cross-platform ONNX Runtime demo for GlossTrace classical textline detection.

Designed for lightweight deployment (Windows / Linux / macOS / HarmonyOS NAPI / edge CPU):
  pip install onnxruntime numpy pillow opencv-python

Usage:
  python examples/onnx_layout_demo.py --image path/to/page.png --model weights/layout_yolo11s_v3.onnx
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw


def letterbox(im: Image.Image, target: int = 1024) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    w, h = im.size
    scale = min(target / w, target / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = im.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (target, target), (114, 114, 114))
    pad_x = (target - nw) // 2
    pad_y = (target - nh) // 2
    canvas.paste(resized, (pad_x, pad_y))
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))[None, ...]  # NCHW
    return arr, scale, (float(pad_x), float(pad_y))


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.45) -> List[int]:
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        area_i = np.maximum(1e-6, (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1]))
        area_o = np.maximum(1e-6, (boxes[order[1:], 2] - boxes[order[1:], 0]) * (boxes[order[1:], 3] - boxes[order[1:], 1]))
        iou = inter / (area_i + area_o - inter)
        order = order[1:][iou <= iou_thr]
    return keep


def sort_rtl_columns(boxes: List[List[float]]) -> List[List[float]]:
    if len(boxes) <= 1:
        return boxes
    widths = sorted(b[2] - b[0] for b in boxes)
    col_tol = max(8.0, widths[len(widths) // 2]) * 0.55
    cols = []
    for b in sorted(boxes, key=lambda x: -((x[0] + x[2]) * 0.5)):
        cx = (b[0] + b[2]) * 0.5
        best = min((c for c in cols if abs(cx - c["cx"]) <= col_tol), key=lambda c: abs(cx - c["cx"]), default=None)
        if best is None:
            cols.append({"cx": cx, "boxes": [b]})
        else:
            best["boxes"].append(b)
            best["cx"] = sum((x[0] + x[2]) * 0.5 for x in best["boxes"]) / len(best["boxes"])
    cols.sort(key=lambda c: -c["cx"])
    out: List[List[float]] = []
    for c in cols:
        c["boxes"].sort(key=lambda x: (x[1], -((x[0] + x[2]) * 0.5)))
        out.extend(c["boxes"])
    return out


def detect_onnx(model_path: pathlib.Path, image_path: pathlib.Path, imgsz: int = 1024, conf: float = 0.25, iou: float = 0.45):
    import onnxruntime as ort

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess = ort.InferenceSession(str(model_path), providers=providers)
    inp_name = sess.get_inputs()[0].name

    im = Image.open(image_path).convert("RGB")
    orig_w, orig_h = im.size
    blob, scale, (px, py) = letterbox(im, imgsz)

    t0 = time.perf_counter()
    pred = sess.run(None, {inp_name: blob})[0]  # (1, 5, 21504)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    pred = np.squeeze(pred, axis=0).T  # (21504, 5): cx, cy, w, h, score
    scores = pred[:, 4]
    mask = scores >= conf
    pred = pred[mask]
    scores = scores[mask]
    if pred.shape[0] == 0:
        return {"line_count": 0, "elapsed_ms": round(dt_ms, 1), "lines": []}, im

    cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    x1 = np.clip((cx - bw * 0.5 - px) / scale, 0.0, orig_w)
    y1 = np.clip((cy - bh * 0.5 - py) / scale, 0.0, orig_h)
    x2 = np.clip((cx + bw * 0.5 - px) / scale, 0.0, orig_w)
    y2 = np.clip((cy + bh * 0.5 - py) / scale, 0.0, orig_h)
    xyxy = np.stack([x1, y1, x2, y2], axis=1)

    keep = nms_boxes(xyxy, scores, iou_thr=iou)
    raw = [[float(xyxy[i, 0]), float(xyxy[i, 1]), float(xyxy[i, 2]), float(xyxy[i, 3]), float(scores[i])]
           for i in keep if (xyxy[i, 2] - xyxy[i, 0]) >= 6 and (xyxy[i, 3] - xyxy[i, 1]) >= 12]
    ordered = sort_rtl_columns(raw)

    lines = [
        {
            "index": idx,
            "bbox": [round(b[0], 1), round(b[1], 1), round(b[2], 1), round(b[3], 1)],
            "bbox_norm": [round(b[0] / orig_w, 4), round(b[1] / orig_h, 4), round(b[2] / orig_w, 4), round(b[3] / orig_h, 4)],
            "conf": round(b[4], 4),
        }
        for idx, b in enumerate(ordered)
    ]
    return {"ok": True, "line_count": len(lines), "elapsed_ms": round(dt_ms, 1), "lines": lines}, im


def main() -> None:
    ap = argparse.ArgumentParser(description="GlossTrace ONNX Runtime lightweight layout demo (no PyTorch required).")
    ap.add_argument("--image", required=True, type=pathlib.Path)
    ap.add_argument("--model", default=pathlib.Path("weights/layout_yolo11s_v3.onnx"), type=pathlib.Path)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--save-vis", type=pathlib.Path, default=None)
    args = ap.parse_args()

    out, im = detect_onnx(args.model, args.image, conf=args.conf, iou=args.iou)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if args.save_vis:
        vis = im.copy()
        d = ImageDraw.Draw(vis)
        for line in out["lines"]:
            x1, y1, x2, y2 = line["bbox"]
            d.rectangle([x1, y1, x2, y2], outline="#0D7A5F", width=3)
        vis.save(args.save_vis)


if __name__ == "__main__":
    main()
