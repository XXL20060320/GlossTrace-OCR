#!/usr/bin/env python3
"""Unified lightweight end-to-end pipeline for GlossTrace-OCR (v1.1).

Drop-in conceptual counterpart to multi-module classical OCR pipelines (e.g. TongGuOCR),
but in a ~1.83 GB pure-PyTorch package with ZERO OpenMMLab/mmcv compilation:
  - Whole-page GlossTrace-V4.1-Champion-0.9B OCR (1.81 GB, ~2.04 GB VRAM, per-char confidence)
  - Optional read-only YOLO11s_v3 line localization (18.3 MB, 98.30% F1 vs TongGuOCR 5/5, ~35 ms/page)
  - Lossless guarantee: line coordinates NEVER reorder or overwrite whole-page OCR text (0.00 pp loss).
"""
from __future__ import annotations

import pathlib
from typing import Any, Dict, Optional, Union

from PIL import Image

from .engine import GlossTraceOCR


class GlossTracePipeline:
    """Single-call lightweight ancient Chinese vertical OCR + optional line-box localization."""

    def __init__(
        self,
        model_path_or_id: Optional[str] = None,
        layout_weights: Optional[Union[str, pathlib.Path]] = None,
        device: str = "auto",
        hub: str = "auto",
        enable_layout: bool = True,
    ):
        self.ocr = GlossTraceOCR(model_path_or_id=model_path_or_id, device=device, hub=hub)
        self.enable_layout = bool(enable_layout)
        self._layout_weights = layout_weights
        self._device = device
        self._layout = None

    def ensure_loaded(self) -> None:
        self.ocr.ensure_loaded()
        if self.enable_layout and self._layout is None:
            from .layout import GlossTraceLayoutDetector
            self._layout = GlossTraceLayoutDetector(self._layout_weights, device=self._device)
            self._layout.ensure_loaded()

    def run(
        self,
        image: Union[str, pathlib.Path, bytes, Image.Image],
        simplified: bool = False,
        return_char_details: bool = True,
        with_layout: Optional[bool] = None,
    ) -> Dict[str, Any]:
        self.ocr.ensure_loaded()
        res = self.ocr.recognize(
            image,
            simplified=simplified,
            return_char_details=return_char_details,
        )
        use_lay = self.enable_layout if with_layout is None else bool(with_layout)
        if use_lay:
            if self._layout is None:
                from .layout import GlossTraceLayoutDetector
                self._layout = GlossTraceLayoutDetector(self._layout_weights, device=self._device)
                self._layout.ensure_loaded()
            res["layout"] = self._layout.detect(image)
        return res
