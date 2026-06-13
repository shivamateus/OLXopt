"""Residual-based mispricing score.

For each listing we have a predicted price range (P10/P50/P90) and the asking
price. The mispricing signal is how far the asking price sits *below* the
predicted median, normalised by the predicted spread (the model's uncertainty):

    residual_z = (P50 - asking) / spread,   spread = max(P90 - P10, eps)

Higher z = cheaper than comparable items. ``asking < P10`` is a strong signal.

The ``reasons`` payload explains *why* a listing is flagged (badges in the UI),
including the optional Phase-3 "underpriced because the listing is bad" boost:
a cheap item with poor photos/vague text is likely under-marketed, not broken.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

_EPS = 1.0


def score_opportunities(
    pred: pd.DataFrame,
    quality: dict[int, dict[str, float]] | None = None,
) -> pd.DataFrame:
    """Add residual_z, score and reasons columns to a predictions frame.

    `pred` must have columns: p10, p50, p90, asking (and ideally listing_id).
    `quality` optionally maps listing_id -> quality features for the bad-listing
    boost. Returns a frame sorted by score descending.
    """
    df = pred.copy()
    spread = (df["p90"] - df["p10"]).clip(lower=_EPS)
    df["residual_z"] = (df["p50"] - df["asking"]) / spread
    df["discount_pct"] = ((df["p50"] - df["asking"]) / df["p50"].clip(lower=_EPS)).clip(-5, 1)
    df["below_p10"] = df["asking"] < df["p10"]

    quality = quality or {}
    reasons: list[dict[str, Any]] = []
    boosts: list[float] = []
    has_ids = "listing_id" in df.columns
    for _, row in df.iterrows():
        lid = (
            int(row["listing_id"])
            if has_ids and not pd.isna(row.get("listing_id"))
            else None
        )
        q = quality.get(lid, {}) if lid is not None else {}
        text_poor = float(q.get("q_text_poor", 0.0))
        image_poor = float(q.get("q_image_poor", 0.0))

        # A genuinely underpriced listing that *also* looks poorly presented is a
        # higher-confidence flip (seller under-marketed). Small additive boost.
        under_marketed = bool(row["residual_z"] > 0 and (text_poor >= 0.5 or image_poor >= 0.5))
        boost = 0.25 * (text_poor + image_poor) if row["residual_z"] > 0 else 0.0
        boosts.append(boost)

        reasons.append(
            {
                "below_p10": bool(row["below_p10"]),
                "discount_pct": round(float(row["discount_pct"]), 3),
                "under_marketed": under_marketed,
                "text_poor": round(text_poor, 3),
                "image_poor": round(image_poor, 3),
            }
        )

    df["score"] = df["residual_z"] + np.asarray(boosts)
    df["reasons"] = reasons
    return df.sort_values("score", ascending=False).reset_index(drop=True)
