"""Source-agnostic ingestion contract.

Every marketplace (OLX.pt now; Wallapop / Standvirtual / Vinted later) implements
`SourceAdapter`, yielding normalised `RawListing` objects. Whether a source pulls
from an official API or scrapes HTML/JSON is an implementation detail hidden
behind this interface, so the rest of the pipeline never changes.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol, runtime_checkable


@dataclass(slots=True)
class RawImage:
    url: str
    position: int = 0


@dataclass(slots=True)
class RawSeller:
    external_id: str
    name: str | None = None
    seller_type: str | None = None  # "private" | "business"


@dataclass(slots=True)
class RawListing:
    source: str
    external_id: str
    url: str
    title: str
    description: str | None = None
    category: str | None = None
    location: str | None = None
    price: float | None = None
    currency: str = "EUR"
    posted_at: datetime | None = None
    seller: RawSeller | None = None
    images: list[RawImage] = field(default_factory=list)
    raw_payload: dict | None = None

    def content_hash(self) -> str:
        """Stable hash over the fields that matter for re-embedding decisions."""
        parts = [
            self.title or "",
            self.description or "",
            f"{self.price}",
            "|".join(img.url for img in self.images),
        ]
        return hashlib.sha256("".join(parts).encode("utf-8")).hexdigest()


@runtime_checkable
class SourceAdapter(Protocol):
    """A marketplace ingestion source."""

    source: str

    def iter_listings(
        self, category: str | None = None, max_items: int | None = None
    ) -> Iterator[RawListing]:
        ...


__all__ = ["RawImage", "RawSeller", "RawListing", "SourceAdapter"]
