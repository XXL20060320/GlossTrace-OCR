#!/usr/bin/env python3
"""Offline tests for per-char suspect annotation and CLI line-preserving txt.

These import no torch/transformers and need no model weights, so they run
on a bare checkout.
"""
from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from glosstrace_ocr.char_details import annotate_suspects, is_cjk_char
from glosstrace_ocr.cli import _result_text


class TestAnnotateSuspects(unittest.TestCase):
    def test_flags_low_confidence_cjk_only(self):
        chars = [
            {"ch": "大", "conf": 0.99},
            {"ch": "般", "conf": 0.98},
            {"ch": "若", "conf": 0.50},
            {"ch": "○", "conf": 0.10},
        ]
        avg_conf, suspect_count = annotate_suspects(chars)
        self.assertEqual([c["idx"] for c in chars], [0, 1, 2, 3])
        self.assertEqual([c["suspect"] for c in chars], [False, False, True, False])
        self.assertEqual(suspect_count, 1)
        self.assertAlmostEqual(avg_conf, (0.99 + 0.98 + 0.50) / 3, places=4)

    def test_no_cjk_chars(self):
        chars = [{"ch": "○", "conf": 0.10}]
        avg_conf, suspect_count = annotate_suspects(chars)
        self.assertEqual((avg_conf, suspect_count), (0.0, 0))
        self.assertFalse(chars[0]["suspect"])
        self.assertFalse(chars[0]["is_cjk"])

    def test_is_cjk_char_ranges(self):
        self.assertTrue(is_cjk_char("漢"))
        self.assertTrue(is_cjk_char("\U00020000"))  # CJK Ext-B
        self.assertFalse(is_cjk_char("○"))
        self.assertFalse(is_cjk_char("A"))


class TestResultText(unittest.TestCase):
    def test_prefers_text_with_lines(self):
        res = {"text": "甲乙丙丁", "text_with_lines": "甲乙\n丙丁",
               "native_lines": ["甲乙", "丙丁"]}
        self.assertEqual(_result_text(res), "甲乙\n丙丁")

    def test_falls_back_to_native_lines(self):
        res = {"text": "甲乙丙丁", "native_lines": ["甲乙", "丙丁"]}
        self.assertEqual(_result_text(res), "甲乙\n丙丁")

    def test_single_line_uses_text(self):
        res = {"text": "甲乙", "native_lines": ["甲乙"]}
        self.assertEqual(_result_text(res), "甲乙")


if __name__ == "__main__":
    unittest.main()
