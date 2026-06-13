"""De-duplication clustering tests (offline)."""

import numpy as np

from olxopt.dedup.cluster import DedupItem, cluster_listings, hamming_hex


def test_hamming_hex():
    assert hamming_hex("ffff", "ffff") == 0
    assert hamming_hex("ffff", "fffe") == 1
    assert hamming_hex("0000", "ffff") == 16
    # mismatched lengths treated as very different
    assert hamming_hex("ff", "ffff") == 64


def test_cluster_by_phash():
    items = [
        DedupItem(listing_id=1, phashes=["ffffffffffffffff"]),
        DedupItem(listing_id=2, phashes=["fffffffffffffffe"]),  # 1 bit off -> same item
        DedupItem(listing_id=3, phashes=["0000000000000000"]),  # different
    ]
    mapping = cluster_listings(items, phash_max_dist=6)
    assert mapping[1] == mapping[2]
    assert mapping[3] != mapping[1]


def test_cluster_by_embedding_cosine():
    base = np.ones(8, dtype=np.float32)
    near = base + 0.01
    far = -base
    items = [
        DedupItem(listing_id=1, phashes=[], fused_vec=base),
        DedupItem(listing_id=2, phashes=[], fused_vec=near),
        DedupItem(listing_id=3, phashes=[], fused_vec=far),
    ]
    mapping = cluster_listings(items, cos_threshold=0.93)
    assert mapping[1] == mapping[2]
    assert mapping[3] != mapping[1]
    # cluster id is the smallest listing id in the cluster
    assert mapping[1] == 1
