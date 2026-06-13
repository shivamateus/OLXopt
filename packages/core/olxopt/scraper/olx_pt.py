"""OLX.pt ingestion adapter.

Two interchangeable implementations behind the same `SourceAdapter` contract:

* ``OlxApiAdapter`` — the preferred path, using the official OLX Group API
  (https://developer.olxgroup.com). PHASE-1 OPEN QUESTION: confirm the API grants
  marketplace-wide listing *search* (what a deal-finder needs) rather than only
  managing your own ads. The search call below is isolated in one method so the
  exact endpoint/shape can be corrected once verified, without touching mapping.

* ``OlxScrapeAdapter`` — fallback. Parses schema.org ``Product`` JSON-LD embedded
  in listing pages (stable, standardised markup) so the parser is robust to
  cosmetic HTML changes and unit-testable against saved fixtures.

``get_olx_adapter()`` picks the implementation from settings (``OLX_SOURCE``).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import datetime

from selectolax.parser import HTMLParser

from olxopt.config import get_settings
from olxopt.scraper.base import RawImage, RawListing, RawSeller, SourceAdapter
from olxopt.scraper.fetch import PoliteClient

SOURCE = "olx_pt"


# --------------------------------------------------------------------------- #
# JSON-LD parsing (shared, pure, testable)
# --------------------------------------------------------------------------- #
def _first_product_jsonld(html: str) -> dict | None:
    """Return the first schema.org Product object found in JSON-LD blocks."""
    tree = HTMLParser(html)
    for node in tree.css('script[type="application/ld+json"]'):
        raw = node.text(strip=True)
        if not raw:
            continue
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue
        for obj in _iter_jsonld_objects(data):
            if obj.get("@type") in ("Product", "Offer", "IndividualProduct"):
                return obj
    return None


def _iter_jsonld_objects(data: object) -> Iterator[dict]:
    """Flatten JSON-LD which may be a dict, a list, or use @graph."""
    if isinstance(data, list):
        for item in data:
            yield from _iter_jsonld_objects(item)
    elif isinstance(data, dict):
        if "@graph" in data and isinstance(data["@graph"], list):
            yield from _iter_jsonld_objects(data["@graph"])
        yield data


def _extract_price(product: dict) -> tuple[float | None, str]:
    offers = product.get("offers") or {}
    if isinstance(offers, list):
        offers = offers[0] if offers else {}
    price = offers.get("price")
    currency = offers.get("priceCurrency") or "EUR"
    try:
        return (float(price) if price is not None else None, currency)
    except (TypeError, ValueError):
        return (None, currency)


def _extract_images(product: dict) -> list[RawImage]:
    image = product.get("image")
    urls: list[str] = []
    if isinstance(image, str):
        urls = [image]
    elif isinstance(image, list):
        urls = [u for u in image if isinstance(u, str)]
    elif isinstance(image, dict) and isinstance(image.get("url"), str):
        urls = [image["url"]]
    return [RawImage(url=u, position=i) for i, u in enumerate(urls)]


def parse_listing_jsonld(html: str, url: str, external_id: str | None = None) -> RawListing | None:
    """Parse a listing detail page's JSON-LD into a RawListing. Pure function."""
    product = _first_product_jsonld(html)
    if product is None:
        return None

    price, currency = _extract_price(product)
    ext_id = (
        external_id
        or product.get("sku")
        or product.get("productID")
        or url.rstrip("/").split("/")[-1]
    )

    seller_obj = product.get("seller")
    offers = product.get("offers")
    if seller_obj is None and isinstance(offers, dict):
        seller_obj = offers.get("seller")
    seller = None
    if isinstance(seller_obj, dict) and seller_obj.get("name"):
        seller = RawSeller(external_id=str(seller_obj["name"]), name=seller_obj["name"])

    return RawListing(
        source=SOURCE,
        external_id=str(ext_id),
        url=url,
        title=product.get("name") or "",
        description=product.get("description"),
        category=_category_of(product),
        location=_location_of(product),
        price=price,
        currency=currency,
        seller=seller,
        images=_extract_images(product),
        raw_payload=product,
    )


def _category_of(product: dict) -> str | None:
    cat = product.get("category")
    if isinstance(cat, dict):
        return cat.get("name")
    return cat if isinstance(cat, str) else None


def _location_of(product: dict) -> str | None:
    offers = product.get("offers")
    if isinstance(offers, dict):
        area = offers.get("areaServed") or offers.get("availableAtOrFrom")
        if isinstance(area, dict):
            return area.get("name") or area.get("address")
        if isinstance(area, str):
            return area
    return None


def extract_listing_urls(html: str) -> list[str]:
    """Pull listing detail URLs from a search/results page."""
    tree = HTMLParser(html)
    urls: list[str] = []
    seen: set[str] = set()
    for a in tree.css("a[href]"):
        href = a.attributes.get("href") or ""
        # OLX.pt item pages live under /d/anuncio/ (PT) or contain "ID...".
        if "/d/anuncio/" in href or "/anuncio/" in href:
            full = href if href.startswith("http") else f"https://www.olx.pt{href}"
            if full not in seen:
                seen.add(full)
                urls.append(full)
    return urls


# --------------------------------------------------------------------------- #
# Adapters
# --------------------------------------------------------------------------- #
class OlxScrapeAdapter:
    """Scraper fallback adapter."""

    source = SOURCE
    search_url = "https://www.olx.pt/{category}/"

    def __init__(self, client: PoliteClient | None = None) -> None:
        self._client = client or PoliteClient()

    def iter_listings(
        self, category: str | None = None, max_items: int | None = None
    ) -> Iterator[RawListing]:
        cat = category or "eletronica"
        page = 1
        count = 0
        while True:
            params = {"page": page}
            html = self._client.get_text(self.search_url.format(category=cat), params=params)
            urls = extract_listing_urls(html)
            if not urls:
                break
            for url in urls:
                if max_items is not None and count >= max_items:
                    return
                detail = self._client.get_text(url)
                listing = parse_listing_jsonld(detail, url)
                if listing is not None:
                    count += 1
                    yield listing
            page += 1


class OlxApiAdapter:
    """Official OLX Group API adapter (preferred when an API key is configured)."""

    source = SOURCE

    def __init__(self, client: PoliteClient | None = None) -> None:
        self._settings = get_settings()
        self._client = client or PoliteClient(max_rps=5.0)  # APIs tolerate higher rates

    def _auth_params(self) -> dict:
        # OLX Group API uses an API key header; politeness client sets UA only,
        # so attach the key here. Header name per developer.olxgroup.com docs.
        return {"api_key": self._settings.olx_api_key}

    def iter_listings(
        self, category: str | None = None, max_items: int | None = None
    ) -> Iterator[RawListing]:
        # NOTE: endpoint/params are isolated here pending Phase-1 verification of
        # marketplace-wide search access. Map the JSON response to RawListing.
        base = self._settings.olx_api_base_url.rstrip("/")
        url = f"{base}/listings"
        page = 1
        count = 0
        while True:
            params = {
                **self._auth_params(),
                "country": self._settings.olx_country,
                "category": category,
                "page": page,
            }
            resp = self._client.get(url, params={k: v for k, v in params.items() if v is not None})
            data = resp.json()
            items = data.get("data") or data.get("listings") or []
            if not items:
                break
            for item in items:
                if max_items is not None and count >= max_items:
                    return
                yield self._map_api_item(item)
                count += 1
            page += 1

    def _map_api_item(self, item: dict) -> RawListing:
        seller_obj = item.get("user") or item.get("seller") or {}
        seller = (
            RawSeller(
                external_id=str(seller_obj.get("id")),
                name=seller_obj.get("name"),
                seller_type=seller_obj.get("type"),
            )
            if seller_obj.get("id")
            else None
        )
        images = [
            RawImage(url=img.get("url") or img, position=i)
            for i, img in enumerate(item.get("images") or [])
            if img
        ]
        posted = item.get("created_at")
        posted_at = None
        if isinstance(posted, str):
            try:
                posted_at = datetime.fromisoformat(posted.replace("Z", "+00:00"))
            except ValueError:
                posted_at = None
        return RawListing(
            source=SOURCE,
            external_id=str(item.get("id")),
            url=item.get("url") or "",
            title=item.get("title") or "",
            description=item.get("description"),
            category=str(item.get("category_id") or item.get("category") or "") or None,
            location=(item.get("location") or {}).get("city")
            if isinstance(item.get("location"), dict)
            else item.get("location"),
            price=_api_price(item),
            currency=(item.get("price") or {}).get("currency", "EUR")
            if isinstance(item.get("price"), dict)
            else "EUR",
            posted_at=posted_at,
            seller=seller,
            images=images,
            raw_payload=item,
        )


def _api_price(item: dict) -> float | None:
    price = item.get("price")
    if isinstance(price, dict):
        price = price.get("value") or price.get("amount")
    try:
        return float(price) if price is not None else None
    except (TypeError, ValueError):
        return None


def get_olx_adapter() -> SourceAdapter:
    """Factory: choose API vs scrape adapter from settings."""
    settings = get_settings()
    if settings.olx_source == "api" and settings.olx_api_key:
        return OlxApiAdapter()
    return OlxScrapeAdapter()
