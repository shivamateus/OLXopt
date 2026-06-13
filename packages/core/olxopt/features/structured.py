"""Structured tabular features for the price model.

Kept deliberately simple and dependency-light: derives from the stored listing
fields only. Returned as a flat dict so it can be turned into a DataFrame row.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any


def _age_days(posted_at: datetime | None, now: datetime | None = None) -> float:
    if posted_at is None:
        return -1.0
    now = now or datetime.now(UTC)
    if posted_at.tzinfo is None:
        posted_at = posted_at.replace(tzinfo=UTC)
    return max(0.0, (now - posted_at).total_seconds() / 86400.0)


def structured_features(listing: Any, now: datetime | None = None) -> dict[str, Any]:
    """Build structured features from a Listing ORM object (or duck-typed equiv)."""
    title = (listing.title or "") if hasattr(listing, "title") else ""
    description = getattr(listing, "description", None) or ""
    images = getattr(listing, "images", None) or []
    seller = getattr(listing, "seller", None)

    return {
        "category": getattr(listing, "category", None) or "unknown",
        "location": getattr(listing, "location", None) or "unknown",
        "seller_type": getattr(seller, "seller_type", None) or "unknown",
        "n_photos": len(images),
        "title_len": len(title),
        "desc_len": len(description),
        "title_word_count": len(title.split()),
        "desc_word_count": len(description.split()),
        "posted_age_days": _age_days(getattr(listing, "posted_at", None), now),
    }


# Columns the price model treats as categorical (LightGBM native categoricals).
CATEGORICAL_FEATURES = ["category", "location", "seller_type"]
