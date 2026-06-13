"""Listing-quality feature tests (offline)."""

from olxopt.features.quality import image_quality, text_quality


def test_text_quality_poor_vs_rich():
    poor = text_quality("iPhone", "bom estado ver fotos")
    rich = text_quality(
        "iPhone 12 64GB",
        "Smartphone Apple 64GB, ecra 6.1 polegadas, bateria 89%, desbloqueado, "
        "como novo com caixa e carregador incluido.",
    )
    assert poor["q_vagueness"] == 1.0
    assert poor["q_text_poor"] > rich["q_text_poor"]
    assert rich["q_has_specs"] == 1.0


def test_image_quality_no_images_is_poor():
    q = image_quality([])
    assert q["q_n_images"] == 0.0
    assert q["q_image_poor"] == 1.0
