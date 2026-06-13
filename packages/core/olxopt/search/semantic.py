"""Semantic search: embed a natural-language query and find nearest listings.

Uses pgvector cosine distance over the stored text vectors, so a query like
"vintage Technics turntable" matches mistitled/vaguely-described listings that
keyword alerts miss. This is the engine behind semantic watchlists.
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from olxopt.db.models import Embedding, Listing


@dataclass
class SearchHit:
    listing_id: int
    title: str
    url: str
    price: float | None
    distance: float


def semantic_search(session: Session, query: str, limit: int = 20) -> list[SearchHit]:
    """Embed `query` and return the nearest listings by cosine distance.

    The embedding model is loaded lazily (needs the `ml` extra).
    """
    from olxopt.embeddings.text import TextEmbedder

    qvec = TextEmbedder().embed_query(query)
    return _search_by_vector(session, qvec.tolist(), limit)


def _search_by_vector(session: Session, qvec: list[float], limit: int) -> list[SearchHit]:
    distance = Embedding.text_vec.cosine_distance(qvec).label("distance")
    stmt = (
        select(Listing, distance)
        .join(Embedding, Embedding.listing_id == Listing.id)
        .where(Embedding.text_vec.is_not(None))
        .where(Listing.is_active.is_(True))
        .order_by(distance)
        .limit(limit)
    )
    hits: list[SearchHit] = []
    for listing, dist in session.execute(stmt):
        hits.append(
            SearchHit(
                listing_id=listing.id,
                title=listing.title,
                url=listing.url,
                price=float(listing.price) if listing.price is not None else None,
                distance=float(dist),
            )
        )
    return hits
