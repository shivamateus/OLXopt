"""The quantile price model and its feature assembly.

We predict a listing's *own* asking price (self-supervised) from
``fused_embedding ⊕ structured ⊕ quality`` features, at three quantiles
(P10/P50/P90) using LightGBM. The spread P10..P90 is the model's uncertainty;
the opportunity scorer turns the gap between asking and P50 (relative to spread)
into a mispricing z-score.

Targets are log1p(price) so errors are multiplicative (a €10 miss on a €1000 item
matters less than on a €20 item).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from olxopt.config import FUSED_DIM, get_settings
from olxopt.features.structured import CATEGORICAL_FEATURES

QUANTILES = {"p10": 0.1, "p50": 0.5, "p90": 0.9}
_ARTIFACT_NAME = "price_model.joblib"


@dataclass
class FeatureRow:
    """One training/scoring example."""

    fused_vec: np.ndarray | None
    structured: dict[str, Any]
    quality: dict[str, float]
    price: float | None = None
    listing_id: int | None = None


def build_feature_frame(rows: list[FeatureRow]) -> pd.DataFrame:
    """Assemble FeatureRows into a model-ready DataFrame.

    Embedding dims become columns f0..f{FUSED_DIM-1}; structured/quality features
    are added as-is; categorical columns get pandas 'category' dtype for LightGBM.
    """
    records: list[dict[str, Any]] = []
    for row in rows:
        vec = (
            np.asarray(row.fused_vec, dtype=np.float32)
            if row.fused_vec is not None
            else np.zeros(FUSED_DIM, dtype=np.float32)
        )
        rec: dict[str, Any] = {f"f{i}": float(vec[i]) for i in range(FUSED_DIM)}
        rec.update(row.structured)
        rec.update(row.quality)
        if row.listing_id is not None:
            rec["_listing_id"] = row.listing_id
        if row.price is not None:
            rec["_price"] = float(row.price)
        records.append(rec)

    df = pd.DataFrame.from_records(records)
    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            df[col] = df[col].astype("category")
    return df


def _feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if not c.startswith("_")]


@dataclass
class PriceModel:
    """Three LightGBM quantile boosters sharing one feature set."""

    boosters: dict[str, Any] = field(default_factory=dict)
    feature_names: list[str] = field(default_factory=list)
    categorical: list[str] = field(default_factory=lambda: list(CATEGORICAL_FEATURES))

    def fit(self, df: pd.DataFrame, num_boost_round: int = 300) -> PriceModel:
        import lightgbm as lgb

        if "_price" not in df.columns:
            raise ValueError("training frame needs a '_price' column")
        self.feature_names = _feature_columns(df)
        cats = [c for c in self.categorical if c in self.feature_names]
        X = df[self.feature_names]
        y = np.log1p(df["_price"].to_numpy(dtype=np.float64))
        dataset = lgb.Dataset(X, label=y, categorical_feature=cats, free_raw_data=False)

        for name, alpha in QUANTILES.items():
            params = {
                "objective": "quantile",
                "alpha": alpha,
                "learning_rate": 0.05,
                "num_leaves": 31,
                "min_data_in_leaf": 5,
                "verbosity": -1,
            }
            self.boosters[name] = lgb.train(params, dataset, num_boost_round=num_boost_round)
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a frame with p10/p50/p90 in *price* space (monotonic per row)."""
        if not self.boosters:
            raise RuntimeError("model is not fitted/loaded")
        X = df[self.feature_names]
        preds = {
            name: np.expm1(booster.predict(X)) for name, booster in self.boosters.items()
        }
        stacked = np.vstack([preds["p10"], preds["p50"], preds["p90"]]).T
        # Fix quantile crossing: sort the three predictions per row.
        stacked.sort(axis=1)
        out = pd.DataFrame(
            {"p10": stacked[:, 0], "p50": stacked[:, 1], "p90": stacked[:, 2]},
            index=df.index,
        )
        out[["p10", "p50", "p90"]] = out[["p10", "p50", "p90"]].clip(lower=0.0)
        if "_listing_id" in df.columns:
            out["listing_id"] = df["_listing_id"].to_numpy()
        if "_price" in df.columns:
            out["asking"] = df["_price"].to_numpy()
        return out

    # --- persistence ---
    def save(self, path: Path | None = None) -> Path:
        import joblib

        path = path or _default_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "boosters": self.boosters,
                "feature_names": self.feature_names,
                "categorical": self.categorical,
            },
            path,
        )
        return path

    @classmethod
    def load(cls, path: Path | None = None) -> PriceModel:
        import joblib

        path = path or _default_path()
        if not path.exists():
            raise FileNotFoundError(f"no price model at {path}; run `olxopt train` first")
        blob = joblib.load(path)
        return cls(
            boosters=blob["boosters"],
            feature_names=blob["feature_names"],
            categorical=blob["categorical"],
        )


def _default_path() -> Path:
    return get_settings().artifacts_dir / _ARTIFACT_NAME
