"""Load the trained model and predict the flower type of an image."""
import json
import pathlib

import cv2
import numpy as np
from tensorflow import keras


class FlowerPredictor:
    """Wraps the trained Keras model and the list of class names."""

    def __init__(self, model_path: str, class_names_path: str,
                 height: int, width: int, load_margin: int):
        self.model = keras.models.load_model(model_path)
        self.class_names = json.loads(
            pathlib.Path(class_names_path).read_text())
        self.height = height
        self.width = width
        self.load_margin = load_margin

    def prepare_image(self, image_bytes: bytes) -> np.ndarray:
        """Turn the bytes of an uploaded file into a model input.

        Same steps as for the val/test images: resize a bit larger,
        then cut out the center.
        """
        buffer = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("The uploaded file is not a valid image.")
        # cv2 reads BGR, but the model was trained on RGB images
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        margin = self.load_margin
        image = cv2.resize(image, (self.width + margin,
                                   self.height + margin))
        top = left = margin // 2
        image = image[top:top + self.height, left:left + self.width]
        return np.expand_dims(image, axis=0)

    def predict(self, image_bytes: bytes) -> dict:
        """Return the predicted class, its confidence and all scores."""
        image = self.prepare_image(image_bytes)
        probabilities = self.model.predict(image, verbose=0)[0]
        best = int(np.argmax(probabilities))
        scores = {name: float(prob) for name, prob
                  in zip(self.class_names, probabilities)}
        return {
            "predicted_class": self.class_names[best],
            "confidence": float(probabilities[best]),
            "probabilities": scores,
        }
