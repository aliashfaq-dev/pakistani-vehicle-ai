import numpy as np
from app.pipeline import estimate_colour


def test_empty_crop_is_unknown():
    label, score = estimate_colour(np.zeros((0, 0, 3), dtype=np.uint8))
    assert label == "Unknown"
    assert score == 0.0


def test_colour_estimator_returns_valid_shape():
    image = np.full((100, 160, 3), (20, 20, 220), dtype=np.uint8)
    label, score = estimate_colour(image)
    assert isinstance(label, str)
    assert 0.0 <= score <= 1.0
