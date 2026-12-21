"""Tests for flower_web.py: pages, API and error handling."""
import pytest
from fastapi.testclient import TestClient

from flower_classifier import flower_web
from flower_classifier.flower_predictor import FlowerPredictor
from tests.conftest import CLASS_NAMES


@pytest.fixture
def client(model_files, monkeypatch):
    """Test client that uses the tiny test model instead of the real one."""
    model_path, names_path = model_files
    predictor = FlowerPredictor(str(model_path), str(names_path), 32, 32, 4)
    monkeypatch.setattr(flower_web, "get_predictor", lambda: predictor)
    return TestClient(flower_web.app)


def test_upload_page_has_form(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "<form" in response.text


def test_health(client):
    response = client.get("/health")
    assert response.json() == {"status": "ok"}


def test_predict_returns_json(client, image_bytes):
    files = {"file": ("flower.jpg", image_bytes, "image/jpeg")}
    response = client.post("/predict", files=files)

    assert response.status_code == 200
    assert response.json()["predicted_class"] in CLASS_NAMES


def test_result_page_shows_photo_and_class(client, image_bytes):
    files = {"file": ("flower.jpg", image_bytes, "image/jpeg")}
    response = client.post("/result", files=files)

    assert response.status_code == 200
    assert "It is a" in response.text
    assert "data:image/jpeg;base64," in response.text


def test_bad_file_gives_error_400(client):
    files = {"file": ("notes.txt", b"not an image", "text/plain")}
    response = client.post("/predict", files=files)
    assert response.status_code == 400
