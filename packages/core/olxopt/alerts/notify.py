"""Minimal push notifications via ntfy (https://ntfy.sh).

Set NTFY_URL (e.g. https://ntfy.sh/olxopt-yourtopic). No-op when unset, so the
pipeline runs fine without alerts configured.
"""

from __future__ import annotations

import httpx

from olxopt.config import get_settings


def notify(title: str, message: str, url: str | None = None) -> bool:
    """Send a notification. Returns True if dispatched, False if not configured."""
    settings = get_settings()
    if not settings.ntfy_url:
        return False
    headers = {"Title": title}
    if url:
        headers["Click"] = url
    try:
        resp = httpx.post(
            settings.ntfy_url, data=message.encode("utf-8"), headers=headers, timeout=10
        )
        resp.raise_for_status()
    except httpx.HTTPError:
        return False
    return True
