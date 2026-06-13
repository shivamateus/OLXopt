"""Central configuration, loaded from environment / .env.

Embedding dimensions are fixed here because pgvector columns require a static
dimension. Changing a model means changing the dimension AND running a migration.
Defaults are chosen to be CPU-friendly:
  - image: open_clip ViT-B-32  -> 512 dims
  - text:  multilingual-e5-base -> 768 dims
  - fused: PCA-reduced concat   -> 256 dims
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# --- Embedding dimensions (must match the configured models) ---
IMAGE_DIM = 512
TEXT_DIM = 768
FUSED_DIM = 256


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Database
    database_url: str = Field(
        default="postgresql+psycopg://olxopt:olxopt@localhost:5432/olxopt",
        alias="DATABASE_URL",
    )

    # OLX ingestion
    olx_api_key: str = Field(default="", alias="OLX_API_KEY")
    olx_api_base_url: str = Field(default="https://api.olxgroup.com", alias="OLX_API_BASE_URL")
    olx_country: str = Field(default="pt", alias="OLX_COUNTRY")
    olx_source: str = Field(default="scrape", alias="OLX_SOURCE")  # "api" | "scrape"

    # Politeness (scraper fallback)
    olx_user_agent: str = Field(
        default="OLXopt/0.1 (personal research tool)", alias="OLX_USER_AGENT"
    )
    olx_max_rps: float = Field(default=0.5, alias="OLX_MAX_RPS")
    olx_request_timeout: float = Field(default=20.0, alias="OLX_REQUEST_TIMEOUT")

    # Storage
    data_dir: Path = Field(default=Path("./data"), alias="DATA_DIR")

    # Embedding models
    image_model: str = Field(default="ViT-B-32", alias="IMAGE_MODEL")
    image_pretrained: str = Field(default="laion2b_s34b_b79k", alias="IMAGE_PRETRAINED")
    text_model: str = Field(default="intfloat/multilingual-e5-base", alias="TEXT_MODEL")

    # Alerts
    ntfy_url: str = Field(default="", alias="NTFY_URL")

    @property
    def images_dir(self) -> Path:
        return self.data_dir / "images"

    @property
    def raw_dir(self) -> Path:
        """Raw payload / HTML snapshots, kept so parsers can be re-run offline."""
        return self.data_dir / "raw"

    @property
    def artifacts_dir(self) -> Path:
        return Path(__file__).parent / "pricing" / "artifacts"

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.images_dir, self.raw_dir, self.artifacts_dir):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
