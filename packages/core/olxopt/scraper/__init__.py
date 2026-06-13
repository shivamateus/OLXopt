"""Ingestion adapters. Each marketplace source implements `SourceAdapter`."""

from olxopt.scraper.base import RawImage, RawListing, RawSeller, SourceAdapter

__all__ = ["RawImage", "RawListing", "RawSeller", "SourceAdapter"]
