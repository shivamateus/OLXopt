"""Ingestion pipeline: pull listings from a source adapter into the database.

Upsert semantics keyed on (source, external_id): unchanged listings just bump
`last_seen_at`; changed ones update fields, append a price observation when the
price moved, and re-download images. Image perceptual-hashes are computed on
download for later de-duplication.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from olxopt.config import get_settings
from olxopt.db.models import Listing, ListingImage, PriceObservation, Seller
from olxopt.db.session import session_scope
from olxopt.scraper.base import RawListing, RawSeller
from olxopt.scraper.fetch import PoliteClient
from olxopt.scraper.olx_pt import get_olx_adapter


@dataclass
class IngestStats:
    fetched: int = 0
    created: int = 0
    updated: int = 0
    unchanged: int = 0


def ingest_olx(category: str | None = None, max_items: int | None = None) -> IngestStats:
    settings = get_settings()
    settings.ensure_dirs()
    adapter = get_olx_adapter()
    stats = IngestStats()
    with PoliteClient() as img_client, session_scope() as session:
        for raw in adapter.iter_listings(category=category, max_items=max_items):
            stats.fetched += 1
            _upsert_listing(session, raw, img_client, stats)
            # Commit periodically so a long run is crash-resilient.
            if stats.fetched % 25 == 0:
                session.commit()
    return stats


def _upsert_seller(session: Session, raw: RawSeller | None, source: str) -> Seller | None:
    if raw is None:
        return None
    seller = session.scalar(
        select(Seller).where(Seller.source == source, Seller.external_id == raw.external_id)
    )
    if seller is None:
        seller = Seller(
            source=source,
            external_id=raw.external_id,
            name=raw.name,
            seller_type=raw.seller_type,
        )
        session.add(seller)
        session.flush()
    return seller


def _upsert_listing(
    session: Session, raw: RawListing, img_client: PoliteClient, stats: IngestStats
) -> None:
    existing = session.scalar(
        select(Listing).where(
            Listing.source == raw.source, Listing.external_id == raw.external_id
        )
    )
    new_hash = raw.content_hash()
    now = datetime.now(UTC)

    if existing is not None and existing.content_hash == new_hash:
        existing.last_seen_at = now
        existing.is_active = True
        stats.unchanged += 1
        return

    seller = _upsert_seller(session, raw.seller, raw.source)

    if existing is None:
        listing = Listing(source=raw.source, external_id=raw.external_id)
        session.add(listing)
        stats.created += 1
    else:
        listing = existing
        stats.updated += 1

    price_changed = existing is None or (
        existing.price is not None and float(existing.price) != (raw.price or -1)
    )

    listing.url = raw.url
    listing.title = raw.title
    listing.description = raw.description
    listing.category = raw.category
    listing.location = raw.location
    listing.price = raw.price
    listing.currency = raw.currency
    listing.seller = seller
    listing.posted_at = raw.posted_at
    listing.last_seen_at = now
    listing.is_active = True
    listing.content_hash = new_hash
    listing.raw_payload = raw.raw_payload
    session.flush()

    if raw.price is not None and (price_changed or existing is None):
        session.add(PriceObservation(listing_id=listing.id, price=raw.price))

    _sync_images(session, listing, raw, img_client)


def _sync_images(
    session: Session, listing: Listing, raw: RawListing, img_client: PoliteClient
) -> None:
    # Replace the image set wholesale (simpler than diffing; sets are small).
    for old in list(listing.images):
        session.delete(old)
    session.flush()

    settings = get_settings()
    for raw_img in raw.images:
        dest = settings.images_dir / raw.source / raw.external_id / f"{raw_img.position}.jpg"
        sha256 = phash = None
        width = height = None
        try:
            img_client.download(raw_img.url, dest)
            sha256, phash, width, height = _hash_image(dest)
        except Exception:
            dest_path = None
        else:
            dest_path = str(dest)
        session.add(
            ListingImage(
                listing_id=listing.id,
                url=raw_img.url,
                local_path=dest_path,
                sha256=sha256,
                phash=phash,
                position=raw_img.position,
                width=width,
                height=height,
            )
        )


def _hash_image(path: Path) -> tuple[str | None, str | None, int | None, int | None]:
    """Return (sha256, phash, width, height); tolerant of missing libs."""
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    try:
        import imagehash
        from PIL import Image

        with Image.open(path) as im:
            width, height = im.size
            phash = str(imagehash.phash(im))
        return sha, phash, width, height
    except Exception:
        return sha, None, None, None
