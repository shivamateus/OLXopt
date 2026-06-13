"""Text embeddings via sentence-transformers (multilingual e5, local).

e5 models expect ``query:`` / ``passage:`` prefixes — listings are passages,
search/watchlist queries are queries. Heavy deps imported lazily.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from olxopt.config import TEXT_DIM, get_settings


@lru_cache(maxsize=1)
def _load_model():  # pragma: no cover - requires the `ml` extra + model download
    from sentence_transformers import SentenceTransformer

    settings = get_settings()
    return SentenceTransformer(settings.text_model)


def listing_text(title: str, description: str | None) -> str:
    """Combine title + description into a single passage string."""
    parts = [title.strip()]
    if description:
        parts.append(description.strip())
    return "\n".join(p for p in parts if p)


class TextEmbedder:
    """Embeds text into L2-normalised vectors of dimension TEXT_DIM."""

    dim = TEXT_DIM

    def _encode(self, texts: list[str], prefix: str) -> np.ndarray:  # pragma: no cover
        model = _load_model()
        prefixed = [f"{prefix}{t}" for t in texts]
        vecs = model.encode(prefixed, normalize_embeddings=True, convert_to_numpy=True)
        return vecs.astype(np.float32)

    def embed_passages(self, texts: list[str]) -> np.ndarray:  # pragma: no cover
        return self._encode(texts, prefix="passage: ")

    def embed_query(self, text: str) -> np.ndarray:  # pragma: no cover
        return self._encode([text], prefix="query: ")[0]
