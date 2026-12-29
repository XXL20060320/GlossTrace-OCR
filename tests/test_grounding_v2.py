#!/usr/bin/env python3
"""Unit tests for GlossTrace v2.0 native <|LOC_k|> Grounding parser and LoRA resolver."""
from __future__ import annotations

import os
import pathlib
import tempfile
import unittest
from unittest import mock

from glosstrace_ocr.grounding import parse_loc_lines, resolve_grounding_lora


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
        self.assertEqual(lines[1]["text"], "唐三藏法師玄奘奉詔譯")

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


if __name__ == "__main__":
    unittest.main()
