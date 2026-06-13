"""SQLAlchemy schema.

A single Postgres database holds both the relational data and the pgvector
embedding columns, so opportunity scoring and semantic search can join freely.

Tables:
  sellers            — one row per (source, external seller id)
  listings           — one row per marketplace listing (current state)
  listing_images     — images per listing (downloaded to disk; path stored)
  price_observations — append-only price history (detects drops over time)
  embeddings         — image / text / fused vectors per listing (pgvector)
  opportunities      — scorer output: predicted range + residual z-score
"""

from __future__ import annotations

from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from olxopt.config import FUSED_DIM, IMAGE_DIM, TEXT_DIM


class Base(DeclarativeBase):
    pass


class Seller(Base):
    __tablename__ = "sellers"
    __table_args__ = (UniqueConstraint("source", "external_id", name="uq_seller_source_ext"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source: Mapped[str] = mapped_column(String(32), index=True)
    external_id: Mapped[str] = mapped_column(String(128))
    name: Mapped[str | None] = mapped_column(String(255))
    seller_type: Mapped[str | None] = mapped_column(String(16))  # "private" | "business"
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    listings: Mapped[list[Listing]] = relationship(back_populates="seller")


class Listing(Base):
    __tablename__ = "listings"
    __table_args__ = (UniqueConstraint("source", "external_id", name="uq_listing_source_ext"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source: Mapped[str] = mapped_column(String(32), index=True)  # e.g. "olx_pt"
    external_id: Mapped[str] = mapped_column(String(128))
    url: Mapped[str] = mapped_column(Text)

    title: Mapped[str] = mapped_column(Text)
    description: Mapped[str | None] = mapped_column(Text)
    category: Mapped[str | None] = mapped_column(String(128), index=True)
    location: Mapped[str | None] = mapped_column(String(255))

    price: Mapped[float | None] = mapped_column(Numeric(12, 2), index=True)
    currency: Mapped[str] = mapped_column(String(8), default="EUR")

    seller_id: Mapped[int | None] = mapped_column(ForeignKey("sellers.id"))
    seller: Mapped[Seller | None] = relationship(back_populates="listings")

    # Same-physical-item cluster (filled by the de-dup step).
    cluster_id: Mapped[int | None] = mapped_column(BigInteger, index=True)

    posted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    first_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    last_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, index=True)

    # content_hash detects when a listing's content actually changed, so we can
    # skip re-embedding unchanged listings. raw_payload keeps the source record.
    content_hash: Mapped[str | None] = mapped_column(String(64), index=True)
    raw_payload: Mapped[dict | None] = mapped_column(JSONB)

    images: Mapped[list[ListingImage]] = relationship(
        back_populates="listing", cascade="all, delete-orphan"
    )
    embedding: Mapped[Embedding | None] = relationship(
        back_populates="listing", uselist=False, cascade="all, delete-orphan"
    )
    opportunity: Mapped[Opportunity | None] = relationship(
        back_populates="listing", uselist=False, cascade="all, delete-orphan"
    )
    price_observations: Mapped[list[PriceObservation]] = relationship(
        back_populates="listing", cascade="all, delete-orphan"
    )


class ListingImage(Base):
    __tablename__ = "listing_images"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    listing_id: Mapped[int] = mapped_column(
        ForeignKey("listings.id", ondelete="CASCADE"), index=True
    )
    url: Mapped[str] = mapped_column(Text)
    local_path: Mapped[str | None] = mapped_column(Text)
    sha256: Mapped[str | None] = mapped_column(String(64), index=True)
    phash: Mapped[str | None] = mapped_column(String(32), index=True)
    position: Mapped[int] = mapped_column(Integer, default=0)
    width: Mapped[int | None] = mapped_column(Integer)
    height: Mapped[int | None] = mapped_column(Integer)

    listing: Mapped[Listing] = relationship(back_populates="images")


class PriceObservation(Base):
    __tablename__ = "price_observations"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    listing_id: Mapped[int] = mapped_column(
        ForeignKey("listings.id", ondelete="CASCADE"), index=True
    )
    price: Mapped[float] = mapped_column(Numeric(12, 2))
    observed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    listing: Mapped[Listing] = relationship(back_populates="price_observations")


class Embedding(Base):
    __tablename__ = "embeddings"

    listing_id: Mapped[int] = mapped_column(
        ForeignKey("listings.id", ondelete="CASCADE"), primary_key=True
    )
    image_vec: Mapped[list[float] | None] = mapped_column(Vector(IMAGE_DIM))
    text_vec: Mapped[list[float] | None] = mapped_column(Vector(TEXT_DIM))
    fused_vec: Mapped[list[float] | None] = mapped_column(Vector(FUSED_DIM))
    model_versions: Mapped[dict | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    listing: Mapped[Listing] = relationship(back_populates="embedding")


class Opportunity(Base):
    __tablename__ = "opportunities"

    listing_id: Mapped[int] = mapped_column(
        ForeignKey("listings.id", ondelete="CASCADE"), primary_key=True
    )
    asking: Mapped[float] = mapped_column(Numeric(12, 2))
    predicted_p10: Mapped[float] = mapped_column(Float)
    predicted_p50: Mapped[float] = mapped_column(Float)
    predicted_p90: Mapped[float] = mapped_column(Float)
    # Normalised mispricing: (predicted_p50 - asking) / spread. Higher = cheaper.
    residual_z: Mapped[float] = mapped_column(Float, index=True)
    score: Mapped[float] = mapped_column(Float, index=True)
    # Structured explanation of *why* it's flagged (badges in the UI).
    reasons: Mapped[dict | None] = mapped_column(JSONB)
    scored_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    listing: Mapped[Listing] = relationship(back_populates="opportunity")
