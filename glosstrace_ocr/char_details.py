"""Pure-Python per-character confidence annotation shared by text and bbox modes.

Kept free of torch/transformers imports so the suspect-character logic can be
unit-tested on a bare checkout without model weights or GPU dependencies.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple


def is_cjk_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0x20000 <= cp <= 0x323AF)
        or (0xF900 <= cp <= 0xFAFF)
    )


def annotate_suspects(
    chars: List[Dict[str, Any]],
    suspect_ratio: float = 0.05,
    conf_floor: float = 0.72,
) -> Tuple[float, int]:
    """Annotate chars in place with idx/is_cjk/suspect; return (avg_conf, suspect_count).

    A character is flagged suspect when it is CJK, its confidence is at or
    below the effective threshold (the suspect_ratio quantile of CJK
    confidences, clamped to [conf_floor, 0.95]) and below 0.96.
    """
    cjk_chars = [c for c in chars if is_cjk_char(c["ch"])]
    if not cjk_chars:
        for idx, c in enumerate(chars):
            c["idx"] = idx
            c["is_cjk"] = False
            c["suspect"] = False
        return 0.0, 0

    sorted_confs = sorted(c["conf"] for c in cjk_chars)
    k_idx = max(0, min(len(cjk_chars) - 1, int(math.ceil(len(cjk_chars) * suspect_ratio)) - 1))
    eff_thr = min(0.95, max(conf_floor, sorted_confs[k_idx]))
    for idx, c in enumerate(chars):
        c["idx"] = idx
        is_han = is_cjk_char(c["ch"])
        c["is_cjk"] = is_han
        c["suspect"] = bool(is_han and c["conf"] <= eff_thr and c["conf"] < 0.96)
    avg_conf = round(sum(c["conf"] for c in cjk_chars) / len(cjk_chars), 4)
    suspect_count = sum(1 for c in chars if c["suspect"])
    return avg_conf, suspect_count
