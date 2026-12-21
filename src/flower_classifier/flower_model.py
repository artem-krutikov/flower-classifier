"""Build, train and use the flower classification model."""
import json
import pathlib

import cv2
import hydra
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import tensorflow as tf
from hydra.utils import instantiate
from keras.layers import Dense, Dropout, Input, Rescaling
from omegaconf import DictConfig, OmegaConf
from tensorflow import keras

from flower_classifier.flower_data import load_datasets
from flower_classifier.flower_evaluation import (get_labels_and_predictions,
                                                 make_report,
                                                 plot_confusion_matrix,
                                                 plot_history)


def build_model(model_cfg: DictConfig, data_cfg: DictConfig,
                num_classes: int) -> keras.Sequential:
    """Build and compile the transfer-learning model (MobileNetV2)."""
    imported_model = tf.keras.applications.MobileNetV2(
        include_top=False,
        input_shape=(data_cfg.height, data_cfg.width, 3),
        pooling="avg",
        weights="imagenet")
    for layer in imported_model.layers:
        layer.trainable = False

    dnn_model = keras.Sequential()
    dnn_model.add(Input(shape=(data_cfg.height, data_cfg.width, 3)))
    # MobileNetV2 expects pixels between -1 and 1 instead of 0 and 255
    dnn_model.add(Rescaling(1.0 / 127.5, offset=-1))
    dnn_model.add(imported_model)
    dnn_model.add(Dense(model_cfg.dense_units, activation="relu"))
    dnn_model.add(Dropout(model_cfg.dropout))
    dnn_model.add(Dense(num_classes, activation="softmax"))

    optimizer = instantiate(model_cfg.optimizer)
    dnn_model.compile(optimizer=optimizer,
                      loss="sparse_categorical_crossentropy",
                      metrics=["accuracy"])
    return dnn_model


def train_model(dnn_model, train_set, validation_set, epochs: int, early_cfg: DictConfig):
    """Train the model with early stopping and return the history."""
    early_stopping = keras.callbacks.EarlyStopping(
        monitor=early_cfg.monitor,
        patience=early_cfg.patience,
        restore_best_weights=True)
    history = dnn_model.fit(
        train_set,
        validation_data=validation_set,
        epochs=epochs,
        callbacks=[early_stopping]
    )
    return history


def predict_image(dnn_model, image_path, image_cat: list,
                  data_cfg: DictConfig) -> str:
    """Run inference on a single image and return the predicted category."""
    image = cv2.imread(str(image_path))
    # cv2 reads BGR, but the model was trained on RGB images
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_resized = cv2.resize(image, (data_cfg.width, data_cfg.height))
    image = np.expand_dims(image_resized, axis=0)

    model_pred = dnn_model.predict(image)
    predicted_class = image_cat[np.argmax(model_pred)]
    print("The predicted category is", predicted_class)
    return predicted_class


def log_params(cfg: DictConfig) -> None:
    """Log the most important hyperparameters and the full config."""
    mlflow.log_params({
        "dense_units": cfg.model.dense_units,
        "epochs": cfg.model.epochs,
        "optimizer": cfg.model.optimizer["_target_"],
        "learning_rate": cfg.model.optimizer.learning_rate,
        "batch_size": cfg.data.batch_size,
        "copies_per_image": cfg.data.copies_per_image,
        "dropout": cfg.model.dropout,
        "patience": cfg.model.early_stopping.patience,
    })
    mlflow.log_dict(OmegaConf.to_container(cfg), "config.yaml")


def log_history(history: dict) -> None:
    """Log the train and validation metrics of every epoch."""
    for name, values in history.items():
        for epoch, value in enumerate(values):
            mlflow.log_metric(name, value, step=epoch)


def evaluate_and_log(dnn_model, test_set, image_cat: list,
                     history: dict) -> None:
    """Evaluate on the test set and log metrics, plots and report."""
    test_loss, test_accuracy = dnn_model.evaluate(test_set)
    mlflow.log_metric("test_loss", test_loss)
    mlflow.log_metric("test_accuracy", test_accuracy)
    print("Test accuracy:", test_accuracy)

    y_true, y_pred = get_labels_and_predictions(dnn_model, test_set)

    fig = plot_history(history)
    mlflow.log_figure(fig, "plots/training_curves.png")
    plt.close(fig)

    fig = plot_confusion_matrix(y_true, y_pred, image_cat)
    mlflow.log_figure(fig, "plots/confusion_matrix.png")
    plt.close(fig)

    report = make_report(y_true, y_pred, image_cat)
    mlflow.log_text(report, "classification_report.txt")
    print(report)


def save_and_log_model(dnn_model, image_cat: list,
                       output_cfg: DictConfig) -> None:
    """Save the model and class names to disk and log them in MLflow."""
    model_path = pathlib.Path(output_cfg.model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    dnn_model.save(model_path)
    mlflow.log_artifact(str(model_path))

    class_names_path = pathlib.Path(output_cfg.class_names_path)
    class_names_path.write_text(json.dumps(image_cat))
    mlflow.log_artifact(str(class_names_path))


@hydra.main(version_base="1.3", config_path="../../conf",
            config_name="config")
def main(cfg: DictConfig) -> float:
    """Train the model, log everything in MLflow, return val accuracy."""
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)

    train_set, validation_set, test_set, image_cat = load_datasets(cfg.data)

    with mlflow.start_run():
        log_params(cfg)
        dnn_model = build_model(cfg.model, cfg.data, len(image_cat))
        history = train_model(dnn_model, train_set, validation_set,
                              cfg.model.epochs, cfg.model.early_stopping)
        log_history(history.history)

        best_val_accuracy = max(history.history["val_accuracy"])
        mlflow.log_metric("best_val_accuracy", best_val_accuracy)

        evaluate_and_log(dnn_model, test_set, image_cat, history.history)
        if cfg.output.save_model:
            save_and_log_model(dnn_model, image_cat, cfg.output)

    return best_val_accuracy


if __name__ == "__main__":
    main()