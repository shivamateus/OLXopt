"""Fusion / embedding-concat tests (numpy + sklearn, offline)."""

import numpy as np

from olxopt.config import FUSED_DIM, IMAGE_DIM, TEXT_DIM
from olxopt.embeddings.fuse import FusionModel, concat_modalities


def test_concat_modalities_dim_and_zero_fill():
    img = np.ones(IMAGE_DIM, dtype=np.float32)
    out = concat_modalities(img, None)
    assert out.shape == (IMAGE_DIM + TEXT_DIM,)
    # text half is zero-filled
    assert out[IMAGE_DIM:].sum() == 0.0
    assert out[:IMAGE_DIM].sum() == IMAGE_DIM


def test_fusion_unfitted_pads_to_fused_dim():
    model = FusionModel()
    concat = np.random.rand(3, IMAGE_DIM + TEXT_DIM).astype(np.float32)
    out = model.transform(concat)
    assert out.shape == (3, FUSED_DIM)


def test_fusion_fit_transform_output_dim():
    rng = np.random.default_rng(0)
    concat = rng.standard_normal((50, IMAGE_DIM + TEXT_DIM)).astype(np.float32)
    model = FusionModel().fit(concat)
    out = model.transform(concat)
    assert out.shape == (50, FUSED_DIM)
    assert model.is_fitted


def test_fusion_small_corpus_still_fixed_dim():
    # Fewer samples than FUSED_DIM -> PCA components clamp, but output still padded.
    concat = np.random.rand(4, IMAGE_DIM + TEXT_DIM).astype(np.float32)
    out = FusionModel().fit(concat).transform(concat)
    assert out.shape == (4, FUSED_DIM)
