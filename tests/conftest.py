"""Shared test fixtures: a small config, fake photos and a tiny model."""
import json

import cv2
import numpy as np
import pytest
from hydra import compose, initialize
from tensorflow import keras

CLASS_NAMES = ["daisy", "roses"]


def make_image_bytes() -> bytes:
    """Return the bytes of a random 40x40 JPEG image."""
    image = np.random.randint(0, 255, (40, 40, 3), dtype=np.uint8)
    return cv2.imencode(".jpg", image)[1].tobytes()


@pytest.fixture
def image_bytes() -> bytes:
    """A random JPEG image as bytes, like an uploaded file."""
    return make_image_bytes()


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    """The real Hydra config, but small and fast, writing to tmp_path."""
    monkeypatch.chdir(tmp_path)
    overrides = [
        "data.height=32",
        "data.width=32",
        "data.load_margin=4",
        "data.batch_size=4",
        "data.copies_per_image=1",
        "model.weights=null",
        "model.dense_units=8",
        "model.epochs=1",
        "mlflow.experiment_name=test",
    ]
    with initialize(version_base="1.3", config_path="../conf"):
        config = compose(config_name="config", overrides=overrides)

    db_path = (tmp_path / "mlflow.db").as_posix()
    config.mlflow.tracking_uri = f"sqlite:///{db_path}"
    config.data.data_dir = str(tmp_path / "data")
    config.output.model_path = str(tmp_path / "models" / "model.keras")
    config.output.class_names_path = str(tmp_path / "models" / "names.json")
    return config


@pytest.fixture
def raw_photos(tmp_path):
    """A fake 'flower_photos' folder: 2 classes with 10 photos each."""
    raw_dir = tmp_path / "raw"
    for name in CLASS_NAMES:
        class_dir = raw_dir / name
        class_dir.mkdir(parents=True)
        for i in range(10):
            (class_dir / f"photo{i}.jpg").write_bytes(make_image_bytes())
    return raw_dir


@pytest.fixture
def model_files(tmp_path):
    """A tiny saved Keras model and its class names file."""
    model = keras.Sequential([
        keras.Input(shape=(32, 32, 3)),
        keras.layers.Flatten(),
        keras.layers.Dense(len(CLASS_NAMES), activation="softmax"),
    ])
    model_path = tmp_path / "tiny.keras"
    model.save(model_path)
    names_path = tmp_path / "names.json"
    names_path.write_text(json.dumps(CLASS_NAMES))
    return model_path, names_path
