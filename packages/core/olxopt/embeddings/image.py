"""Image embeddings via open_clip (local, open-source).

Heavy deps (torch, open_clip) are imported lazily so the rest of the package
installs and runs without the `ml` extra.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from olxopt.config import IMAGE_DIM, get_settings


@lru_cache(maxsize=1)
def _load_model():  # pragma: no cover - requires the `ml` extra + model download
    import open_clip
    import torch

    settings = get_settings()
    model, _, preprocess = open_clip.create_model_and_transforms(
        settings.image_model, pretrained=settings.image_pretrained
    )
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return model, preprocess, device


class ImageEmbedder:
    """Embeds images into L2-normalised vectors of dimension IMAGE_DIM."""

    dim = IMAGE_DIM

    def embed_paths(self, paths: list[Path]) -> np.ndarray:  # pragma: no cover
        if not paths:
            return np.zeros((0, self.dim), dtype=np.float32)

        import torch
        from PIL import Image

        model, preprocess, device = _load_model()
        tensors = []
        for p in paths:
            try:
                img = Image.open(p).convert("RGB")
            except Exception:
                # Unreadable image -> zero vector placeholder.
                tensors.append(torch.zeros(3, 224, 224))
                continue
            tensors.append(preprocess(img))
        batch = torch.stack(tensors).to(device)
        with torch.no_grad():
            feats = model.encode_image(batch)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy().astype(np.float32)

    def embed_listing(self, paths: list[Path]) -> np.ndarray | None:
        """One vector per listing = mean of its (normalised) image vectors."""
        if not paths:
            return None
        vecs = self.embed_paths(paths)
        if vecs.shape[0] == 0:
            return None
        mean = vecs.mean(axis=0)
        norm = np.linalg.norm(mean)
        return (mean / norm).astype(np.float32) if norm > 0 else mean.astype(np.float32)
