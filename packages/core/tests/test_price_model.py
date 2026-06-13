"""Price-model tests: real LightGBM fit/predict + injected-bargain detection.

LightGBM and sklearn are core deps, so this runs offline without the `ml` extra.
"""

import numpy as np

from olxopt.config import FUSED_DIM
from olxopt.pricing.model import FeatureRow, PriceModel, build_feature_frame
from olxopt.scoring.opportunity import score_opportunities


def _make_rows(n: int, seed: int = 0) -> list[FeatureRow]:
    rng = np.random.default_rng(seed)
    rows: list[FeatureRow] = []
    for i in range(n):
        vec = rng.standard_normal(FUSED_DIM).astype(np.float32)
        signal = float(vec[0])
        # price is a smooth function of the first embedding dim (+ mild noise)
        price = 100.0 * np.exp(0.6 * signal) * (1.0 + 0.02 * rng.standard_normal())
        rows.append(
            FeatureRow(
                fused_vec=vec,
                structured={"category": "phones", "location": "lisboa", "seller_type": "private",
                            "n_photos": 3, "title_len": 20, "desc_len": 80},
                quality={"q_text_poor": 0.0, "q_image_poor": 0.0},
                price=float(price),
                listing_id=i + 1,
            )
        )
    return rows


def test_build_feature_frame_shape():
    rows = _make_rows(5)
    df = build_feature_frame(rows)
    feat_cols = [c for c in df.columns if not c.startswith("_")]
    # FUSED_DIM embedding cols + 6 structured + 2 quality
    assert len(feat_cols) == FUSED_DIM + 6 + 2
    assert "_price" in df.columns and "_listing_id" in df.columns
    assert str(df["category"].dtype) == "category"


def test_quantiles_monotonic_and_predict():
    rows = _make_rows(120)
    df = build_feature_frame(rows)
    model = PriceModel().fit(df, num_boost_round=80)
    preds = model.predict(df)
    assert (preds["p10"] <= preds["p50"]).all()
    assert (preds["p50"] <= preds["p90"]).all()
    assert (preds["p50"] > 0).all()


def test_injected_bargain_surfaces_top():
    rows = _make_rows(150)
    df = build_feature_frame(rows)
    model = PriceModel().fit(df, num_boost_round=120)

    # Halve one listing's asking price -> it should look strongly underpriced.
    bargain_id = 7
    df_scored = df.copy()
    df_scored.loc[df_scored["_listing_id"] == bargain_id, "_price"] *= 0.5
    preds = model.predict(df_scored)
    out = score_opportunities(preds)

    top_ids = list(out["listing_id"].iloc[:10].astype(int))
    assert bargain_id in top_ids
    bargain_row = out[out["listing_id"] == bargain_id].iloc[0]
    assert bargain_row["residual_z"] > 0
