"""Opt-in end-to-end integration test against a real Postgres + pgvector.

Runs only when BOTH:
  * env OLXOPT_RUN_DB_TESTS=1  (so it never clobbers data accidentally), and
  * the configured DATABASE_URL is reachable and pgvector is installable.

It exercises ingest -> embed -> train -> score with a fake source adapter and
deterministic fake embedders, so neither the network nor the `ml` extra is
needed. WARNING: it resets all tables in the target database.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from olxopt.config import IMAGE_DIM, TEXT_DIM
from olxopt.scraper.base import RawImage, RawListing, RawSeller

pytestmark = pytest.mark.skipif(
    os.environ.get("OLXOPT_RUN_DB_TESTS") != "1",
    reason="set OLXOPT_RUN_DB_TESTS=1 and provide a reachable DATABASE_URL to run",
)


def _db_reachable() -> bool:
    try:
        from sqlalchemy import text

        from olxopt.db.session import get_engine

        with get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


def _fake_listings() -> list[RawListing]:
    listings = []
    for i in range(40):
        # price correlates with a deterministic signal so the model can learn.
        signal = (i % 10) / 10.0
        price = 100.0 * (1.0 + signal)
        listings.append(
            RawListing(
                source="olx_pt",
                external_id=str(1000 + i),
                url=f"https://www.olx.pt/d/anuncio/item-ID{1000 + i}.html",
                title=f"Item {i} {'gb' if i % 2 else ''}",
                description="bom estado" if i % 3 == 0 else f"Item {i} 64gb desbloqueado caixa",
                category="phones",
                location="lisboa",
                price=price,
                seller=RawSeller(
                    external_id=f"s{i % 5}", name=f"seller{i % 5}", seller_type="private"
                ),
                images=[RawImage(url=f"https://img/{i}.jpg", position=0)],
            )
        )
    return listings


class _FakeAdapter:
    source = "olx_pt"

    def iter_listings(self, category=None, max_items=None):
        yield from _fake_listings()


class _FakeText:
    dim = TEXT_DIM

    def embed_passages(self, texts):
        return np.vstack([self._vec(t) for t in texts]).astype(np.float32)

    def embed_query(self, text):
        return self._vec(text)

    @staticmethod
    def _vec(text: str) -> np.ndarray:
        rng = np.random.default_rng(abs(hash(text)) % (2**32))
        v = rng.standard_normal(TEXT_DIM).astype(np.float32)
        return v / (np.linalg.norm(v) or 1.0)


class _FakeImage:
    dim = IMAGE_DIM

    def embed_listing(self, paths):
        rng = np.random.default_rng(len(paths) + 1)
        v = rng.standard_normal(IMAGE_DIM).astype(np.float32)
        return v / (np.linalg.norm(v) or 1.0)


def test_end_to_end(monkeypatch):
    if not _db_reachable():
        pytest.skip("DATABASE_URL not reachable")

    from olxopt.db.session import drop_all, init_db
    from olxopt.pipeline import embed as embed_mod
    from olxopt.pipeline import ingest as ingest_mod
    from olxopt.pipeline.score import score_listings, top_opportunities, train_price_model

    drop_all()
    init_db()

    # Stub the network/model dependencies.
    monkeypatch.setattr(ingest_mod, "get_olx_adapter", lambda: _FakeAdapter())
    monkeypatch.setattr("olxopt.embeddings.text.TextEmbedder", _FakeText)
    monkeypatch.setattr("olxopt.embeddings.image.ImageEmbedder", _FakeImage)
    # Avoid real image downloads (RawImages point at fake URLs).
    monkeypatch.setattr(ingest_mod, "_sync_images", lambda *a, **k: None)

    stats = ingest_mod.ingest_olx(category="phones", max_items=40)
    assert stats.created == 40

    emb = embed_mod.embed_listings()
    assert emb.embedded == 40
    assert emb.fused > 0

    report = train_price_model(num_boost_round=50)
    assert report.n_train == 40

    n = score_listings()
    assert n == 40

    from olxopt.db.session import session_scope

    with session_scope() as session:
        rows = top_opportunities(session, limit=5)
        assert len(rows) == 5
        # scores should be finite and ordered descending
        scores = [opp.score for opp, _ in rows]
        assert scores == sorted(scores, reverse=True)
