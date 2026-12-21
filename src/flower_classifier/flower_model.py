"""Build, train and use the flower classification model."""
import cv2
import hydra
import numpy as np
import tensorflow as tf
from hydra.utils import instantiate
from keras.layers import Dense
from omegaconf import DictConfig
from tensorflow import keras

from flower_classifier.flower_data import load_datasets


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
    dnn_model.add(imported_model)
    dnn_model.add(Dense(model_cfg.dense_units, activation="relu"))
    dnn_model.add(Dense(num_classes, activation="softmax"))

    optimizer = instantiate(model_cfg.optimizer)
    dnn_model.compile(optimizer=optimizer,
                      loss="sparse_categorical_crossentropy",
                      metrics=["accuracy"])
    return dnn_model


def train_model(dnn_model, train_set, validation_set, epochs: int):
    """Train the model and return the training history."""
    history = dnn_model.fit(
        train_set,
        validation_data=validation_set,
        epochs=epochs
    )
    return history


def predict_image(dnn_model, image_path, image_cat: list,
                  data_cfg: DictConfig) -> str:
    """Run inference on a single image and return the predicted category."""
    image = cv2.imread(str(image_path))
    image_resized = cv2.resize(image, (data_cfg.width, data_cfg.height))
    image = np.expand_dims(image_resized, axis=0)

    model_pred = dnn_model.predict(image)
    predicted_class = image_cat[np.argmax(model_pred)]
    print("The predicted category is", predicted_class)
    return predicted_class


@hydra.main(version_base="1.3", config_path="../../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    """Train the model and check it on the test set."""
    train_set, validation_set, test_set, image_cat = load_datasets(cfg.data)
    dnn_model = build_model(cfg.model, cfg.data, len(image_cat))
    train_model(dnn_model, train_set, validation_set, cfg.model.epochs)

    test_loss, test_accuracy = dnn_model.evaluate(test_set)
    print("Test accuracy:", test_accuracy)


if __name__ == "__main__":
    main()