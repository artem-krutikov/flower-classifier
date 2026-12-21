"""Plots and extra evaluation for the trained flower model."""
import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay, classification_report


def get_labels_and_predictions(dnn_model, dataset) -> tuple:
    """Return the true labels and the predicted labels of a dataset."""
    y_true = np.concatenate([labels.numpy() for _, labels in dataset])
    y_pred = np.argmax(dnn_model.predict(dataset), axis=1)
    return y_true, y_pred


def plot_history(history: dict):
    """Plot train and validation accuracy and loss per epoch."""
    fig = Figure(figsize=(10, 4))
    ax_acc, ax_loss = fig.subplots(1, 2)

    ax_acc.plot(history["accuracy"], label="train")
    ax_acc.plot(history["val_accuracy"], label="validation")
    ax_acc.set_title("Accuracy")
    ax_acc.set_xlabel("epoch")
    ax_acc.legend()

    ax_loss.plot(history["loss"], label="train")
    ax_loss.plot(history["val_loss"], label="validation")
    ax_loss.set_title("Loss")
    ax_loss.set_xlabel("epoch")
    ax_loss.legend()
    return fig


def plot_confusion_matrix(y_true, y_pred, class_names: list):
    """Plot which flowers are confused with which other flowers."""
    fig = Figure(figsize=(6, 6))
    ax = fig.subplots()
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=class_names, ax=ax, colorbar=False)
    ax.set_title("Confusion matrix (test set)")
    return fig


def make_report(y_true, y_pred, class_names: list) -> str:
    """Return precision, recall and f1-score per flower class."""
    return classification_report(y_true, y_pred, target_names=class_names)
