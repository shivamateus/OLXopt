"""FastAPI application: read endpoints for the Next.js dashboard.

Endpoints:
  GET  /health
  GET  /opportunities          top deals (ranked by score)
  GET  /listings/{id}          listing detail + fair range + reasons
  POST /search                 semantic search (needs the `ml` extra)
"""

from __future__ import annotations

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy.orm import Session

from olxopt.db.models import Listing, Opportunity
from olxopt.db.session import get_session
from olxopt.pipeline.score import top_opportunities

app = FastAPI(title="OLXopt API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def db() -> Session:
    session = get_session()
    try:
        yield session
    finally:
        session.close()


# --- response models ---
class OpportunityOut(BaseModel):
    listing_id: int
    title: str
    url: str
    asking: float
    p10: float
    p50: float
    p90: float
    score: float
    residual_z: float
    reasons: dict | None
    thumbnail: str | None


class SearchQuery(BaseModel):
    query: str
    limit: int = 20


class SearchHitOut(BaseModel):
    listing_id: int
    title: str
    url: str
    price: float | None
    distance: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/opportunities", response_model=list[OpportunityOut])
def get_opportunities(limit: int = 30, session: Session = Depends(db)) -> list[OpportunityOut]:
    rows = top_opportunities(session, limit=limit)
    return [_opportunity_out(opp, listing) for opp, listing in rows]


@app.get("/listings/{listing_id}", response_model=OpportunityOut)
def get_listing(listing_id: int, session: Session = Depends(db)) -> OpportunityOut:
    listing = session.get(Listing, listing_id)
    if listing is None:
        raise HTTPException(404, "listing not found")
    opp = session.get(Opportunity, listing_id)
    if opp is None:
        raise HTTPException(404, "listing not scored yet")
    return _opportunity_out(opp, listing)


@app.post("/search", response_model=list[SearchHitOut])
def post_search(body: SearchQuery, session: Session = Depends(db)) -> list[SearchHitOut]:
    from olxopt.search.semantic import semantic_search

    hits = semantic_search(session, body.query, limit=body.limit)
    return [
        SearchHitOut(
            listing_id=h.listing_id, title=h.title, url=h.url, price=h.price, distance=h.distance
        )
        for h in hits
    ]


def _opportunity_out(opp: Opportunity, listing: Listing) -> OpportunityOut:
    thumb = None
    if listing.images:
        first = min(listing.images, key=lambda i: i.position)
        thumb = first.local_path or first.url
    return OpportunityOut(
        listing_id=listing.id,
        title=listing.title,
        url=listing.url,
        asking=float(opp.asking),
        p10=opp.predicted_p10,
        p50=opp.predicted_p50,
        p90=opp.predicted_p90,
        score=opp.score,
        residual_z=opp.residual_z,
        reasons=opp.reasons,
        thumbnail=thumb,
    )
