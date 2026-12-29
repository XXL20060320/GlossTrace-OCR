#!/usr/bin/env python3
"""Export a searchable dual-layer PDF from `cli.py --bbox --format jsonl` output.

Each line's text is placed directly inside its native 1:1 `<|LOC_k|>` bounding box
as an invisible (render_mode=3) text layer over the original scan image.

Usage:
  pip install -r requirements-grounding.txt pymupdf
  python cli.py ./book_scans/ --bbox --format jsonl --out book_bbox.jsonl
  python examples/export_searchable_pdf.py book_bbox.jsonl ./book_scans/ --out searchable_book.pdf
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from PIL import Image


def build_searchable_pdf(jsonl_path: pathlib.Path, image_root: pathlib.Path, out_pdf: pathlib.Path) -> int:
    try:
        import fitz  # PyMuPDF
    except ImportError:
        print(
            "[GlossTrace-PDF] 写出双层 PDF 需要安装 PyMuPDF：`pip install pymupdf`",
            file=sys.stderr,
        )
        return 1

    records = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        print("[GlossTrace-PDF] JSONL 为空，未生成 PDF。", file=sys.stderr)
        return 1

    doc = fitz.open()
    written = 0
    for rec in records:
        if rec.get("status") == "error":
            continue
        src = rec.get("source", "")
        img_p = image_root if image_root.is_file() else (image_root / src)
        if not img_p.is_file():
            print(f"[警告] 找不到原图，跳过：{img_p}", file=sys.stderr)
            continue

        with Image.open(img_p) as im:
            W, H = im.size

        page = doc.new_page(width=float(W), height=float(H))
        page.insert_image(page.rect, filename=str(img_p))

        for ln in rec.get("lines") or []:
            txt = (ln.get("text") or "").strip()
            bbox = ln.get("bbox")
            if not txt or not bbox or len(bbox) != 4:
                continue
            x1, y1, x2, y2 = [float(v) for v in bbox]
            bw = max(6.0, x2 - x1)
            bh = max(10.0, y2 - y1)
            # Distribute characters evenly top-to-bottom inside the vertical textline box
            step_y = bh / max(1, len(txt))
            fontsize = max(6.0, min(bw * 0.85, step_y * 0.92))
            for ci, ch in enumerate(txt):
                cy = y1 + (ci + 0.82) * step_y
                cx = x1 + max(0.0, (bw - fontsize) * 0.5)
                page.insert_text(
                    fitz.Point(cx, min(float(H) - 1.0, cy)),
                    ch,
                    fontname="china-ts",
                    fontsize=fontsize,
                    render_mode=3,  # invisible selectable/searchable text layer
                )
        written += 1

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_pdf), garbage=4, deflate=True)
    doc.close()
    print(f"[GlossTrace-PDF] 已写出双层可检索 PDF：{out_pdf}（共 {written} 页）", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="将 GlossTrace v2.0 --bbox JSONL 导出为双层可检索 PDF")
    ap.add_argument("jsonl", type=pathlib.Path, help="cli.py --bbox --format jsonl 生成的 JSONL 路径")
    ap.add_argument("images", type=pathlib.Path, help="原图文件或原图所在目录")
    ap.add_argument("--out", "-o", type=pathlib.Path, required=True, help="输出双层 PDF 路径")
    args = ap.parse_args()
    return build_searchable_pdf(args.jsonl, args.images, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
