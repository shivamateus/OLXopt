"""Train the price model and score listings into the opportunities table.

`build_rows` is shared by training and scoring so the exact same features are
used in both — the cardinal rule that makes residuals meaningful.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from olxopt.db.models import Embedding, Listing, Opportunity
from olxopt.db.session import session_scope
from olxopt.dedup.cluster import DedupItem, cluster_listings
from olxopt.features.quality import image_quality, text_quality
from olxopt.features.structured import structured_features
from olxopt.pricing.model import FeatureRow, PriceModel, build_feature_frame
from olxopt.scoring.opportunity import score_opportunities


@dataclass
class TrainReport:
    n_train: int
    mae_log: float
    coverage_80: float  # fraction of asking prices within [P10, P90]


def build_rows(listings: list[Listing], require_price: bool) -> list[FeatureRow]:
    rows: list[FeatureRow] = []
    for lst in listings:
        if require_price and lst.price is None:
            continue
        emb = lst.embedding
        fused = np.asarray(emb.fused_vec) if (emb and emb.fused_vec is not None) else None
        quality = {
            **text_quality(lst.title, lst.description),
            **image_quality([Path(i.local_path) for i in lst.images if i.local_path]),
        }
        rows.append(
            FeatureRow(
                fused_vec=fused,
                structured=structured_features(lst),
                quality=quality,
                price=float(lst.price) if lst.price is not None else None,
                listing_id=lst.id,
            )
        )
    return rows


def train_price_model(num_boost_round: int = 300) -> TrainReport:
    with session_scope() as session:
        listings = _active_with_embeddings(session)
        rows = build_rows(listings, require_price=True)
        if len(rows) < 10:
            raise RuntimeError(
                f"only {len(rows)} priced+embedded listings; need >=10 to train"
            )
        frame = build_feature_frame(rows)
        model = PriceModel().fit(frame, num_boost_round=num_boost_round)
        model.save()

        preds = model.predict(frame)
        asking = preds["asking"].to_numpy()
        mae_log = float(
            np.mean(np.abs(np.log1p(preds["p50"].to_numpy()) - np.log1p(asking)))
        )
        coverage = float(
            np.mean((asking >= preds["p10"].to_numpy()) & (asking <= preds["p90"].to_numpy()))
        )
        return TrainReport(n_train=len(rows), mae_log=mae_log, coverage_80=coverage)


def score_listings() -> int:
    """Predict, score, cluster, and upsert opportunities. Returns rows scored."""
    model = PriceModel.load()
    with session_scope() as session:
        listings = _active_with_embeddings(session)
        rows = build_rows(listings, require_price=True)
        if not rows:
            return 0
        frame = build_feature_frame(rows)
        preds = model.predict(frame)

        quality_lookup = {
            r.listing_id: r.quality for r in rows if r.listing_id is not None
        }
        scored = score_opportunities(preds, quality=quality_lookup)

        _update_clusters(session, listings)
        _write_opportunities(session, scored)
        return len(scored)


def top_opportunities(session: Session, limit: int = 20) -> list[tuple[Opportunity, Listing]]:
    stmt = (
        select(Opportunity, Listing)
        .join(Listing, Listing.id == Opportunity.listing_id)
        .where(Listing.is_active.is_(True))
        .order_by(Opportunity.score.desc())
        .limit(limit)
    )
    return list(session.execute(stmt))


# --------------------------------------------------------------------------- #
def _active_with_embeddings(session: Session) -> list[Listing]:
    stmt = (
        select(Listing)
        .join(Embedding, Embedding.listing_id == Listing.id)
        .where(Listing.is_active.is_(True))
    )
    return list(session.scalars(stmt))


def _update_clusters(session: Session, listings: list[Listing]) -> None:
    items = [
        DedupItem(
            listing_id=lst.id,
            phashes=[i.phash for i in lst.images if i.phash],
            fused_vec=np.asarray(lst.embedding.fused_vec)
            if (lst.embedding and lst.embedding.fused_vec is not None)
            else None,
        )
        for lst in listings
    ]
    mapping = cluster_listings(items)
    by_id = {lst.id: lst for lst in listings}
    for lid, cid in mapping.items():
        by_id[lid].cluster_id = cid


def _write_opportunities(session: Session, scored) -> None:
    for _, row in scored.iterrows():
        lid = int(row["listing_id"])
        opp = session.get(Opportunity, lid)
        if opp is None:
            opp = Opportunity(listing_id=lid)
            session.add(opp)
        opp.asking = float(row["asking"])
        opp.predicted_p10 = float(row["p10"])
        opp.predicted_p50 = float(row["p50"])
        opp.predicted_p90 = float(row["p90"])
        opp.residual_z = float(row["residual_z"])
        opp.score = float(row["score"])
        opp.reasons = row["reasons"]
