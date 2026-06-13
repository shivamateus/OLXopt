"""Listing-quality signals.

These feed two things:
  1. the price model (quality correlates with price), and
  2. the Phase-3 "underpriced *because the listing is bad*" detector — a cheap,
     good-looking item described by a poor listing is a high-confidence flip.

Text quality is pure-Python. Image quality uses OpenCV/Pillow on local files and
degrades gracefully if an image is missing/unreadable.
"""

from __future__ import annotations

import re
from pathlib import Path

_VAGUE_TERMS = re.compile(
    r"\b(bom estado|como novo|usado|varios|vários|ver fotos|conforme fotos|otimo|ótimo)\b",
    re.IGNORECASE,
)
_SPEC_HINT = re.compile(
    r"\b(\d+\s?(gb|tb|mhz|ghz|cm|mm|kg|w|v|mah|pol|\"|polegadas))\b", re.IGNORECASE
)


def text_quality(title: str, description: str | None) -> dict[str, float]:
    """Heuristic text-quality features in [0, 1]-ish ranges."""
    title = title or ""
    desc = description or ""
    full = f"{title} {desc}".strip()
    n_chars = max(1, len(full))
    letters = [c for c in full if c.isalpha()]
    upper_ratio = (sum(c.isupper() for c in letters) / len(letters)) if letters else 0.0
    digit_ratio = sum(c.isdigit() for c in full) / n_chars

    return {
        "q_text_len": float(len(full)),
        "q_desc_word_count": float(len(desc.split())),
        "q_upper_ratio": float(upper_ratio),
        "q_digit_ratio": float(digit_ratio),
        "q_has_specs": 1.0 if _SPEC_HINT.search(full) else 0.0,
        "q_vagueness": 1.0 if _VAGUE_TERMS.search(full) else 0.0,
        # Composite "looks poorly written": short + vague + no specs.
        "q_text_poor": _poorness(
            len(desc.split()), _VAGUE_TERMS.search(full), _SPEC_HINT.search(full)
        ),
    }


def _poorness(desc_words: int, vague: object, specs: object) -> float:
    score = 0.0
    if desc_words < 8:
        score += 0.5
    if vague:
        score += 0.25
    if not specs:
        score += 0.25
    return min(1.0, score)


def image_quality(paths: list[Path]) -> dict[str, float]:
    """Image-quality features: sharpness, resolution, brightness, count.

    Returns neutral defaults when OpenCV/Pillow or the files are unavailable.
    """
    default = {
        "q_n_images": float(len(paths)),
        "q_sharpness": 0.0,
        "q_resolution": 0.0,
        "q_brightness": 0.0,
        "q_image_poor": 0.0,
    }
    if not paths:
        default["q_image_poor"] = 1.0
        return default

    try:
        import cv2
        import numpy as np
    except Exception:  # pragma: no cover - opencv missing
        return default

    sharpness_vals: list[float] = []
    res_vals: list[float] = []
    bright_vals: list[float] = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sharpness_vals.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
        h, w = gray.shape[:2]
        res_vals.append(float(h * w))
        bright_vals.append(float(np.mean(gray)))

    if not sharpness_vals:
        default["q_image_poor"] = 1.0
        return default

    sharpness = float(np.mean(sharpness_vals))
    resolution = float(np.mean(res_vals))
    brightness = float(np.mean(bright_vals))
    # "Poor" = blurry OR low-res OR very dark/blown-out.
    poor = 0.0
    if sharpness < 100:  # Laplacian variance < ~100 is typically blurry
        poor += 0.5
    if resolution < 200_000:  # < ~0.2 MP
        poor += 0.25
    if brightness < 40 or brightness > 220:
        poor += 0.25
    return {
        "q_n_images": float(len(paths)),
        "q_sharpness": sharpness,
        "q_resolution": resolution,
        "q_brightness": brightness,
        "q_image_poor": min(1.0, poor),
    }
