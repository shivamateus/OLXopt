"""Embedding pipeline: compute image + text + fused vectors for listings.

Two stages:
  1. ``embed_listings`` — per-listing image and text vectors (needs the `ml` extra).
  2. ``recompute_fused`` — fit/refresh the fusion PCA over the whole corpus and
     write fused vectors used by the price model, de-dup and ANN search.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from olxopt.config import get_settings
from olxopt.db.models import Embedding, Listing
from olxopt.db.session import session_scope
from olxopt.embeddings.fuse import FusionModel, concat_modalities


@dataclass
class EmbedStats:
    embedded: int = 0
    fused: int = 0


def embed_listings(rebuild: bool = False, batch_size: int = 32) -> EmbedStats:
    """Compute image + text vectors for listings that lack them."""
    from olxopt.embeddings.image import ImageEmbedder
    from olxopt.embeddings.text import TextEmbedder, listing_text

    image_embedder = ImageEmbedder()
    text_embedder = TextEmbedder()
    stats = EmbedStats()

    with session_scope() as session:
        listings = _listings_needing_embedding(session, rebuild)
        for chunk in _chunks(listings, batch_size):
            texts = [listing_text(lst.title, lst.description) for lst in chunk]
            text_vecs = text_embedder.embed_passages(texts)
            for lst, tvec in zip(chunk, text_vecs, strict=True):
                paths = [Path(img.local_path) for img in lst.images if img.local_path]
                ivec = image_embedder.embed_listing(paths)
                _store_vectors(session, lst.id, ivec, tvec, image_embedder, text_embedder)
                stats.embedded += 1
            session.commit()

    stats.fused = recompute_fused()
    return stats


def _listings_needing_embedding(session: Session, rebuild: bool) -> list[Listing]:
    stmt = select(Listing).where(Listing.is_active.is_(True))
    if not rebuild:
        stmt = stmt.outerjoin(Embedding, Embedding.listing_id == Listing.id).where(
            Embedding.listing_id.is_(None)
        )
    return list(session.scalars(stmt))


def _store_vectors(
    session: Session,
    listing_id: int,
    image_vec: np.ndarray | None,
    text_vec: np.ndarray,
    image_embedder: object,
    text_embedder: object,
) -> None:
    emb = session.get(Embedding, listing_id)
    if emb is None:
        emb = Embedding(listing_id=listing_id)
        session.add(emb)
    emb.image_vec = image_vec.tolist() if image_vec is not None else None
    emb.text_vec = text_vec.tolist()
    emb.model_versions = {
        "image": f"{get_settings().image_model}/{get_settings().image_pretrained}",
        "text": get_settings().text_model,
    }


def recompute_fused() -> int:
    """Fit the fusion PCA over all (image,text) embeddings and write fused vectors."""
    with session_scope() as session:
        embs = list(session.scalars(select(Embedding)))
        if not embs:
            return 0
        concat = np.vstack(
            [
                concat_modalities(
                    np.asarray(e.image_vec) if e.image_vec is not None else None,
                    np.asarray(e.text_vec) if e.text_vec is not None else None,
                )
                for e in embs
            ]
        )
        model = FusionModel().fit(concat)
        model.save()
        fused = model.transform(concat)
        for emb, fvec in zip(embs, fused, strict=True):
            emb.fused_vec = fvec.tolist()
        return len(embs)


def _chunks(items: list, n: int):
    for i in range(0, len(items), n):
        yield items[i : i + n]
