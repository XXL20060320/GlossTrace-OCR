#!/usr/bin/env python3
"""Unit & regression tests for GlossTrace-OCR lightweight layout & WBF utilities."""
from __future__ import annotations

import pathlib
import sys
import unittest
import numpy as np
from PIL import Image

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from glosstrace_ocr.layout import (
    GlossTraceLayoutDetector,
    _box_iou,
    _sort_classical_reading_order,
    _suppress_nested,
    _wbf_asym_fuse,
)


class TestLayoutUtils(unittest.TestCase):
    def test_box_iou(self):
        self.assertAlmostEqual(_box_iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
        self.assertAlmostEqual(_box_iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)
        self.assertAlmostEqual(_box_iou([0, 0, 10, 10], [5, 0, 15, 10]), 1.0 / 3.0, places=4)

    def test_suppress_nested(self):
        outer = [10, 10, 60, 400, 0.9]
        inner = [15, 20, 55, 200, 0.8]
        neighbor = [100, 10, 150, 400, 0.85]
        kept = _suppress_nested([inner, outer, neighbor], ios_thr=0.7)
        self.assertEqual(len(kept), 2)
        self.assertIn(outer, kept)
        self.assertIn(neighbor, kept)

    def test_sort_classical_rtl_then_top_down(self):
        b_right_bot = [300, 200, 340, 380, 0.9]
        b_right_top = [302, 20, 342, 180, 0.9]
        b_left_top = [100, 20, 140, 380, 0.9]
        ordered = _sort_classical_reading_order([b_left_top, b_right_bot, b_right_top])
        self.assertEqual(ordered, [b_right_top, b_right_bot, b_left_top])

    def test_wbf_asym_rescues_bottom_edge_within_cap(self):
        p_short = [[100, 50, 140, 300, 0.9]]
        p_tall = [[100, 50, 140, 340, 0.9]]  # +40px = 1.0 * width (within 1.5x cap)
        fused_mean = _wbf_asym_fuse([p_short, p_tall], [1.0, 1.0], iou_thr=0.55, final_conf=0.35, y2_max_alpha=0.0)
        fused_asym = _wbf_asym_fuse([p_short, p_tall], [1.0, 1.0], iou_thr=0.55, final_conf=0.35, y2_max_alpha=1.0)
        self.assertEqual(len(fused_mean), 1)
        self.assertEqual(len(fused_asym), 1)
        self.assertAlmostEqual(fused_mean[0][3], 320.0, places=1)
        self.assertAlmostEqual(fused_asym[0][3], 340.0, places=1)
        # x1, y1, x2 stay sharp
        self.assertAlmostEqual(fused_asym[0][0], 100.0, places=1)
        self.assertAlmostEqual(fused_asym[0][1], 50.0, places=1)
        self.assertAlmostEqual(fused_asym[0][2], 140.0, places=1)

    def test_blank_and_tiny_images_no_crash(self):
        v3 = REPO_ROOT / "weights" / "layout_yolo11s_v3.pt"
        if not v3.exists():
            self.skipTest("local layout weights not present")
        det = GlossTraceLayoutDetector()
        blank = Image.fromarray(np.full((640, 480, 3), 245, dtype=np.uint8))
        r1 = det.detect(blank)
        self.assertTrue(r1["ok"])
        self.assertEqual(r1["image_size"], [480, 640])
        self.assertEqual(r1["line_count"], 0)

        tiny = Image.fromarray(np.full((64, 64, 3), 255, dtype=np.uint8))
        r2 = det.detect(tiny)
        self.assertTrue(r2["ok"])
        self.assertEqual(r2["image_size"], [64, 64])

    def test_reading_order_and_schema_on_real_page(self):
        import os
        sample_env = os.environ.get("GLOSSTRACE_SAMPLE_IMAGE", "").strip()
        sample = pathlib.Path(sample_env) if sample_env else None
        has_weights = any(
            (REPO_ROOT / "weights" / name).exists()
            for name in ("layout_yolo11s_v9_main.pt", "layout_yolo11s_v7_single.pt", "layout_yolo11s_v3.pt")
        )
        if not (has_weights and sample and sample.is_file()):
            self.skipTest("local sample/weights not present (set GLOSSTRACE_SAMPLE_IMAGE to enable)")
        det = GlossTraceLayoutDetector()
        r = det.detect(sample)
        self.assertTrue(r["ok"])
        self.assertGreaterEqual(r["line_count"], 15)
        for i, line in enumerate(r["lines"]):
            self.assertEqual(line["index"], i)
            x1, y1, x2, y2 = line["bbox"]
            self.assertLess(x1, x2)
            self.assertLess(y1, y2)
            nx1, ny1, nx2, ny2 = line["bbox_norm"]
            self.assertTrue(0.0 <= nx1 < nx2 <= 1.0)
            self.assertTrue(0.0 <= ny1 < ny2 <= 1.0)


if __name__ == "__main__":
    unittest.main()
