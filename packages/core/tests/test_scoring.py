"""Opportunity scoring tests (pure pandas, offline)."""

import pandas as pd

from olxopt.scoring.opportunity import score_opportunities


def _pred(listing_id, p10, p50, p90, asking):
    return {"listing_id": listing_id, "p10": p10, "p50": p50, "p90": p90, "asking": asking}


def test_residual_z_and_ordering():
    pred = pd.DataFrame(
        [
            _pred(1, 100, 150, 200, 80),   # very cheap -> high z
            _pred(2, 100, 150, 200, 150),  # at median -> z ~ 0
            _pred(3, 100, 150, 200, 220),  # overpriced -> negative z
        ]
    )
    out = score_opportunities(pred)
    # spread = 100; z = (150 - asking)/100
    by_id = {int(r["listing_id"]): r for _, r in out.iterrows()}
    assert round(by_id[1]["residual_z"], 3) == 0.7
    assert round(by_id[2]["residual_z"], 3) == 0.0
    assert round(by_id[3]["residual_z"], 3) == -0.7
    # ranked cheapest-first
    assert list(out["listing_id"]) == [1, 2, 3]


def test_below_p10_flag_and_discount():
    pred = pd.DataFrame([_pred(1, 100, 150, 200, 80)])
    out = score_opportunities(pred)
    reasons = out.iloc[0]["reasons"]
    assert reasons["below_p10"] is True
    # discount vs p50: (150-80)/150
    assert round(reasons["discount_pct"], 3) == round(70 / 150, 3)


def test_under_marketed_boost():
    pred = pd.DataFrame([_pred(1, 100, 150, 200, 120)])
    # poor listing quality -> boost only applies when residual_z > 0
    quality = {1: {"q_text_poor": 1.0, "q_image_poor": 1.0}}
    out = score_opportunities(pred, quality=quality)
    row = out.iloc[0]
    assert row["reasons"]["under_marketed"] is True
    # score = residual_z (0.3) + 0.25*(1+1) = 0.8
    assert round(row["score"], 3) == 0.8
