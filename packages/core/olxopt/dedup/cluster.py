"""De-duplication: cluster listings that depict the same physical item.

Two listings are linked when EITHER any pair of their image perceptual-hashes is
within `phash_max_dist` Hamming distance (re-used/near-identical photos) OR their
fused embeddings have cosine similarity >= `cos_threshold` (same item, different
photos/text). Linked listings are merged into clusters via union-find.

Clusters power: collapsing relist spam in the feed, and per-item price history.
Pure functions — unit-testable without a database.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DedupItem:
    listing_id: int
    phashes: list[str]
    fused_vec: np.ndarray | None = None


class _DSU:
    def __init__(self, ids: list[int]) -> None:
        self.parent = {i: i for i in ids}

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def hamming_hex(a: str, b: str) -> int:
    """Hamming distance between two equal-length hex hash strings."""
    if not a or not b or len(a) != len(b):
        return 64  # treat as "very different"
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def cluster_listings(
    items: list[DedupItem],
    phash_max_dist: int = 6,
    cos_threshold: float = 0.93,
) -> dict[int, int]:
    """Return listing_id -> cluster_id (cluster_id = smallest listing_id in cluster)."""
    ids = [it.listing_id for it in items]
    dsu = _DSU(ids)

    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i], items[j]
            if _phash_match(a.phashes, b.phashes, phash_max_dist) or _vec_match(
                a.fused_vec, b.fused_vec, cos_threshold
            ):
                dsu.union(a.listing_id, b.listing_id)

    return {it.listing_id: dsu.find(it.listing_id) for it in items}


def _phash_match(a: list[str], b: list[str], max_dist: int) -> bool:
    for ha in a:
        for hb in b:
            if hamming_hex(ha, hb) <= max_dist:
                return True
    return False


def _vec_match(a: np.ndarray | None, b: np.ndarray | None, threshold: float) -> bool:
    if a is None or b is None:
        return False
    return _cosine(np.asarray(a), np.asarray(b)) >= threshold
