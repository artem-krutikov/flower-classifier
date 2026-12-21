"""Tests for flower_evaluation.py: plots and report."""
import numpy as np
import tensorflow as tf

from flower_classifier import flower_evaluation


class FakeModel:
    """Model that always gives the same 3 predictions."""

    def predict(self, dataset):
        return np.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3]])


def test_get_labels_and_predictions():
    dataset = tf.data.Dataset.from_tensor_slices(
        (np.zeros((3, 2)), np.array([0, 1, 1]))).batch(2)
    y_true, y_pred = flower_evaluation.get_labels_and_predictions(
        FakeModel(), dataset)

    assert list(y_true) == [0, 1, 1]
    assert list(y_pred) == [0, 1, 0]


def test_plot_history_has_accuracy_and_loss():
    history = {"accuracy": [0.5, 0.8], "val_accuracy": [0.4, 0.7],
               "loss": [1.0, 0.5], "val_loss": [1.1, 0.6]}
    fig = flower_evaluation.plot_history(history)

    titles = [ax.get_title() for ax in fig.axes]
    assert titles == ["Accuracy", "Loss"]


def test_plot_confusion_matrix_has_title():
    fig = flower_evaluation.plot_confusion_matrix(
        [0, 1, 1], [0, 1, 0], ["daisy", "roses"])
    assert fig.axes[0].get_title() == "Confusion matrix (test set)"


def test_make_report_mentions_every_class():
    report = flower_evaluation.make_report(
        [0, 1, 1], [0, 1, 0], ["daisy", "roses"])
    assert "daisy" in report
    assert "roses" in report
