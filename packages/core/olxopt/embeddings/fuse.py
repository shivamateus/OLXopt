"""Fuse image + text embeddings into a single vector.

The fused vector is the core signal the price model and de-dup operate on. We
concatenate the (normalised) image and text vectors and reduce to FUSED_DIM with
PCA, which de-correlates the two modalities and keeps the gradient-boosted price
model fast. The fitted PCA is persisted so embedding new listings is consistent.

Pure numpy/sklearn — no torch — so this is unit-testable offline.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from olxopt.config import FUSED_DIM, IMAGE_DIM, TEXT_DIM, get_settings

_ARTIFACT_NAME = "fusion_pca.joblib"


def concat_modalities(
    image_vec: np.ndarray | None, text_vec: np.ndarray | None
) -> np.ndarray:
    """Concatenate image+text into a fixed (IMAGE_DIM+TEXT_DIM,) vector.

    Missing modalities are zero-filled so every listing yields a vector.
    """
    img = (
        np.asarray(image_vec, dtype=np.float32)
        if image_vec is not None
        else np.zeros(IMAGE_DIM, dtype=np.float32)
    )
    txt = (
        np.asarray(text_vec, dtype=np.float32)
        if text_vec is not None
        else np.zeros(TEXT_DIM, dtype=np.float32)
    )
    return np.concatenate([img, txt]).astype(np.float32)


def _pad_to_fused(vecs: np.ndarray) -> np.ndarray:
    """Pad/truncate columns to exactly FUSED_DIM (pgvector needs a fixed dim)."""
    n, d = vecs.shape
    if d == FUSED_DIM:
        return vecs.astype(np.float32)
    if d > FUSED_DIM:
        return vecs[:, :FUSED_DIM].astype(np.float32)
    out = np.zeros((n, FUSED_DIM), dtype=np.float32)
    out[:, :d] = vecs
    return out


class FusionModel:
    """Fits/loads a PCA that maps concat(image, text) -> FUSED_DIM."""

    def __init__(self, pca: object | None = None) -> None:
        self._pca = pca

    @property
    def is_fitted(self) -> bool:
        return self._pca is not None

    def fit(self, concat_matrix: np.ndarray) -> FusionModel:
        from sklearn.decomposition import PCA

        n_samples, n_features = concat_matrix.shape
        n_components = min(FUSED_DIM, n_samples, n_features)
        n_components = max(1, n_components)
        pca = PCA(n_components=n_components, random_state=0)
        pca.fit(concat_matrix)
        self._pca = pca
        return self

    def transform(self, concat_matrix: np.ndarray) -> np.ndarray:
        if self._pca is None:
            # Unfitted fallback: pad/truncate the raw concat to FUSED_DIM so the
            # pipeline still runs (e.g. tiny corpora before the first PCA fit).
            return _pad_to_fused(concat_matrix)
        reduced = self._pca.transform(concat_matrix)
        return _pad_to_fused(reduced)

    def save(self, path: Path | None = None) -> Path:
        import joblib

        path = path or _default_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._pca, path)
        return path

    @classmethod
    def load(cls, path: Path | None = None) -> FusionModel:
        import joblib

        path = path or _default_path()
        if not path.exists():
            return cls(pca=None)
        return cls(pca=joblib.load(path))


def _default_path() -> Path:
    return get_settings().artifacts_dir / _ARTIFACT_NAME
