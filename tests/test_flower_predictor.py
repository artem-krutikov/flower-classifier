"""Tests for flower_predictor.py: image preparation and prediction."""
import pytest

from flower_classifier.flower_predictor import FlowerPredictor
from tests.conftest import CLASS_NAMES


def make_predictor(model_files) -> FlowerPredictor:
    model_path, names_path = model_files
    return FlowerPredictor(str(model_path), str(names_path), 32, 32, 4)


def test_prepare_image_gives_model_input(model_files, image_bytes):
    predictor = make_predictor(model_files)
    assert predictor.prepare_image(image_bytes).shape == (1, 32, 32, 3)


def test_prepare_image_rejects_non_image(model_files):
    predictor = make_predictor(model_files)
    with pytest.raises(ValueError):
        predictor.prepare_image(b"this is not an image")


def test_predict_returns_class_and_probabilities(model_files, image_bytes):
    result = make_predictor(model_files).predict(image_bytes)

    assert result["predicted_class"] in CLASS_NAMES
    assert sum(result["probabilities"].values()) == pytest.approx(1.0)
    assert result["confidence"] == max(result["probabilities"].values())
