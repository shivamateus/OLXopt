"""Engine / session management and schema initialisation."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from olxopt.config import FUSED_DIM, TEXT_DIM, get_settings
from olxopt.db.models import Base


@lru_cache
def get_engine() -> Engine:
    settings = get_settings()
    return create_engine(settings.database_url, pool_pre_ping=True, future=True)


@lru_cache
def _session_factory() -> sessionmaker[Session]:
    return sessionmaker(bind=get_engine(), expire_on_commit=False, future=True)


def get_session() -> Session:
    return _session_factory()()


@contextmanager
def session_scope() -> Iterator[Session]:
    """Transactional scope: commit on success, rollback on error."""
    session = get_session()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_db() -> None:
    """Create the pgvector extension, all tables, and the vector ANN indexes.

    Idempotent — safe to run repeatedly. Used by `olxopt db init`.
    """
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(engine)
    _create_vector_indexes(engine)


def _create_vector_indexes(engine: Engine) -> None:
    """HNSW indexes for cosine ANN search over the fused and text vectors.

    fused_vec powers opportunity de-dup / nearest-comparable lookups;
    text_vec powers semantic watchlists / search.
    """
    statements = [
        "CREATE INDEX IF NOT EXISTS ix_embeddings_fused_hnsw "
        "ON embeddings USING hnsw (fused_vec vector_cosine_ops)",
        "CREATE INDEX IF NOT EXISTS ix_embeddings_text_hnsw "
        "ON embeddings USING hnsw (text_vec vector_cosine_ops)",
    ]
    # Reference dims so static analysers keep the imports; pgvector validates at insert.
    assert FUSED_DIM > 0 and TEXT_DIM > 0
    with engine.begin() as conn:
        for stmt in statements:
            conn.execute(text(stmt))


def drop_all() -> None:
    """Drop every table (destructive — used by tests and `db reset`)."""
    Base.metadata.drop_all(get_engine())
