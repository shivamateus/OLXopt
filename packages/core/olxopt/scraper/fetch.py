"""Polite HTTP client for the scraper fallback path.

Enforces a minimum interval between requests (rate limiting), retries with
exponential backoff on 429/5xx, and persists raw response bodies to disk so
parsers can be re-run offline when selectors change — without re-fetching.
"""

from __future__ import annotations

import time
from pathlib import Path

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from olxopt.config import get_settings


class RetryableHTTPError(Exception):
    """Raised on 429/5xx so tenacity backs off and retries."""


class PoliteClient:
    """A thin, rate-limited wrapper around httpx.Client."""

    def __init__(self, max_rps: float | None = None) -> None:
        settings = get_settings()
        if max_rps is None:
            max_rps = settings.olx_max_rps
        self._min_interval = 1.0 / max_rps if max_rps > 0 else 0.0
        self._last_request = 0.0
        self._client = httpx.Client(
            headers={"User-Agent": settings.olx_user_agent},
            timeout=settings.olx_request_timeout,
            follow_redirects=True,
        )

    def __enter__(self) -> PoliteClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def _throttle(self) -> None:
        if self._min_interval <= 0:
            return
        elapsed = time.monotonic() - self._last_request
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last_request = time.monotonic()

    @retry(
        retry=retry_if_exception_type(RetryableHTTPError),
        wait=wait_exponential(multiplier=2, min=2, max=60),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def get(self, url: str, *, params: dict | None = None) -> httpx.Response:
        self._throttle()
        resp = self._client.get(url, params=params)
        if resp.status_code == 429 or resp.status_code >= 500:
            raise RetryableHTTPError(f"{resp.status_code} for {url}")
        resp.raise_for_status()
        return resp

    def get_text(self, url: str, *, params: dict | None = None) -> str:
        return self.get(url, params=params).text

    def download(self, url: str, dest: Path) -> Path:
        """Download a binary asset (image) to dest, skipping if it already exists."""
        if dest.exists() and dest.stat().st_size > 0:
            return dest
        resp = self.get(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(resp.content)
        return dest


def save_raw(name: str, body: str) -> Path:
    """Persist a raw response body under DATA_DIR/raw for offline re-parsing."""
    settings = get_settings()
    settings.raw_dir.mkdir(parents=True, exist_ok=True)
    path = settings.raw_dir / name
    path.write_text(body, encoding="utf-8")
    return path
