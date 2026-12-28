from __future__ import annotations

import io
import pathlib
import re
from typing import Union

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

_DIRTY_RE = re.compile(r"\\n|[\r\n\t]+")


def clean_display_text(s: str) -> str:
    return _DIRTY_RE.sub("", str(s)).strip()


def normalize_ancient_image(src: Union[str, pathlib.Path, bytes, Image.Image]) -> Image.Image:
    """Safely open & normalize any ancient-book scan (EXIF portrait, 16-bit TIFF, CMYK, RGBA, 1-bit) to RGB."""
    if isinstance(src, Image.Image):
        im = src
    elif isinstance(src, (bytes, bytearray)):
        try:
            im = Image.open(io.BytesIO(src))
            im.load()
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ValueError("无法解析图片数据，请确认是未损坏的 PNG/JPG/WEBP/TIFF 图像") from exc
    else:
        p = pathlib.Path(src)
        if not p.is_file():
            raise FileNotFoundError(f"找不到图像文件：{p}")
        try:
            im = Image.open(p)
            im.load()
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ValueError(f"无法解析图片文件 {p.name}，请确认未损坏") from exc

    # Normalize smartphone EXIF orientation so vertical text stays upright
    try:
        im = ImageOps.exif_transpose(im)
    except Exception:
        pass

    # Handle 16-bit grayscale TIFF museum scans safely (Pillow .convert('RGB') clips values > 255 to white!)
    if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        arr = np.asarray(im, dtype=np.float32)
        lo, hi = float(arr.min()), float(arr.max())
        if hi > lo:
            arr = (arr - lo) / (hi - lo) * 255.0
        else:
            arr = np.zeros_like(arr)
        im = Image.fromarray(arr.astype(np.uint8)).convert("RGB")
    elif im.mode == "RGBA":
        # Composite transparent PNG onto warm paper-white instead of black
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3])
        im = bg
    elif im.mode != "RGB":
        im = im.convert("RGB")

    return im
