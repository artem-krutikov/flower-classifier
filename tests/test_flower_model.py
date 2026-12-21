"""Tests for flower_model.py: model building and a full training run."""
import json
import pathlib

import mlflow

from flower_classifier import flower_data, flower_model
from tests.conftest import CLASS_NAMES


def test_build_model_output_shape(cfg):
    model = flower_model.build_model(cfg.model, cfg.data, num_classes=2)
    assert model.output_shape == (None, 2)


def test_main_trains_logs_and_saves(cfg, raw_photos):
    flower_data.build_dataset(raw_photos, cfg.data)

    best_val_accuracy = flower_model.main(cfg)

    assert 0.0 <= best_val_accuracy <= 1.0
    assert pathlib.Path(cfg.output.model_path).exists()
    names_path = pathlib.Path(cfg.output.class_names_path)
    assert json.loads(names_path.read_text()) == CLASS_NAMES

    runs = mlflow.search_runs(experiment_names=["test"])
    assert len(runs) == 1
    assert "metrics.test_accuracy" in runs.columns
