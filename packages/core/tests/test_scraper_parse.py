"""Parser tests against saved HTML fixtures (no network)."""

from pathlib import Path

from olxopt.scraper.olx_pt import extract_listing_urls, parse_listing_jsonld

FIXTURES = Path(__file__).parent / "fixtures"


def _read(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def test_parse_listing_jsonld_extracts_core_fields():
    html = _read("olx_listing.html")
    listing = parse_listing_jsonld(html, url="https://www.olx.pt/d/anuncio/x-ID998877.html")
    assert listing is not None
    assert listing.source == "olx_pt"
    assert listing.external_id == "998877"
    assert listing.title == "iPhone 12 64GB Azul"
    assert listing.price == 230.0
    assert listing.currency == "EUR"
    assert listing.category == "Telemóveis e Tablets"
    assert listing.location == "Lisboa"
    assert [img.url for img in listing.images] == [
        "https://img.olx.pt/998877/photo-0.jpg",
        "https://img.olx.pt/998877/photo-1.jpg",
    ]
    assert listing.seller is not None and listing.seller.name == "Joao"


def test_content_hash_changes_with_price():
    html = _read("olx_listing.html")
    a = parse_listing_jsonld(html, url="https://www.olx.pt/d/anuncio/x-ID998877.html")
    b = parse_listing_jsonld(html, url="https://www.olx.pt/d/anuncio/x-ID998877.html")
    assert a.content_hash() == b.content_hash()
    b.price = 199.0
    assert a.content_hash() != b.content_hash()


def test_extract_listing_urls_dedupes_and_filters():
    urls = extract_listing_urls(_read("olx_search.html"))
    assert "https://www.olx.pt/d/anuncio/iphone-12-64gb-ID998877.html" in urls
    assert "https://www.olx.pt/d/anuncio/macbook-air-ID112233.html" in urls
    # the /ajuda/contactos link must be filtered out
    assert all("contactos" not in u for u in urls)
    # de-duplicated
    assert len(urls) == len(set(urls)) == 2
