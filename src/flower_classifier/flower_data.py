"""Download the flower photos and build the train/val/test dataset."""
import pathlib
import random

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

HEIGHT, WIDTH = 180, 180
# Images are loaded a bit larger so the crop layers have room to crop.
LOAD_HEIGHT, LOAD_WIDTH = HEIGHT + 20, WIDTH + 20
TRAINING_BATCH_SIZE = 32
DATASET_DIRNAME = "flower_photos"
FLOWERS_URL = ("https://storage.googleapis.com/download.tensorflow.org/"
               "example_images/flower_photos.tgz")
DATA_DIR = pathlib.Path("data")
COPIES_PER_IMAGE = 5
VAL_RATIO = 0.15
TEST_RATIO = 0.15
SEED = 123


def download_flowers_data() -> pathlib.Path:
    """Download the flower photos dataset and return its local path."""
    extracted_dir = pathlib.Path(tf.keras.utils.get_file(
        DATASET_DIRNAME, origin=FLOWERS_URL, untar=True))
    # The archive has its own "flower_photos" folder inside,
    # so the class folders can be one level deeper.
    if (extracted_dir / DATASET_DIRNAME).is_dir():
        extracted_dir = extracted_dir / DATASET_DIRNAME
    print(extracted_dir)
    return extracted_dir


def build_augmentation() -> keras.Sequential:
    """Augmentation for extra train images: rotate, crop, flip, contrast."""
    return keras.Sequential([
        layers.RandomRotation(0.2),
        layers.RandomCrop(HEIGHT, WIDTH),
        layers.RandomFlip("horizontal"),
        layers.RandomContrast(0.2),
    ], name="data_augmentation")


def split_images(image_paths: list, val_ratio: float,
                 test_ratio: float, seed: int) -> dict:
    """Shuffle the images of one class and split them in train/val/test."""
    paths = sorted(image_paths)
    random.Random(seed).shuffle(paths)
    n_val = int(len(paths) * val_ratio)
    n_test = int(len(paths) * test_ratio)
    return {
        "val": paths[:n_val],
        "test": paths[n_val:n_val + n_test],
        "train": paths[n_val + n_test:],
    }


def to_uint8(image: np.ndarray) -> np.ndarray:
    """Convert a float image back to a normal 0-255 image."""
    return np.clip(image, 0, 255).astype(np.uint8)


def save_image(image_path: pathlib.Path, out_dir: pathlib.Path,
               copies: int, center_crop, augmentation) -> None:
    """Save the cropped image and `copies` augmented versions of it."""
    image = cv2.imread(str(image_path))
    if image is None:
        return
    image = cv2.resize(image, (LOAD_WIDTH, LOAD_HEIGHT))
    batch = np.expand_dims(image, axis=0)

    cropped = to_uint8(center_crop(batch).numpy()[0])
    cv2.imwrite(str(out_dir / image_path.name), cropped)

    for i in range(copies):
        augmented = to_uint8(augmentation(batch, training=True).numpy()[0])
        name = f"{image_path.stem}_aug{i}{image_path.suffix}"
        cv2.imwrite(str(out_dir / name), augmented)


def build_dataset(flowers_data: pathlib.Path,
                  output_dir: pathlib.Path = DATA_DIR) -> pathlib.Path:
    """Split the original photos in train/val/test and save them.

    The split happens BEFORE augmentation and only train images get
    augmented copies. So no copy of a val/test photo is in train.
    """
    augmentation = build_augmentation()
    center_crop = layers.CenterCrop(HEIGHT, WIDTH)

    class_dirs = [d for d in flowers_data.iterdir() if d.is_dir()]
    for class_dir in class_dirs:
        splits = split_images(list(class_dir.glob("*")), VAL_RATIO,
                              TEST_RATIO, SEED)
        for split_name, image_paths in splits.items():
            out_dir = output_dir / split_name / class_dir.name
            out_dir.mkdir(parents=True, exist_ok=True)
            copies = COPIES_PER_IMAGE if split_name == "train" else 0
            for image_path in image_paths:
                save_image(image_path, out_dir, copies,
                           center_crop, augmentation)
        print(f"{class_dir.name}: done")

    print(f"Dataset saved to {output_dir}")
    return output_dir


def load_split(split_dir: pathlib.Path, shuffle: bool):
    """Load one folder (train, val or test) as a dataset."""
    return tf.keras.preprocessing.image_dataset_from_directory(
        split_dir,
        image_size=(HEIGHT, WIDTH),
        batch_size=TRAINING_BATCH_SIZE,
        shuffle=shuffle,
        seed=SEED)


def load_datasets(data_dir: pathlib.Path = DATA_DIR):
    """Load the train, validation and test datasets."""
    train_set = load_split(data_dir / "train", shuffle=True)
    validation_set = load_split(data_dir / "val", shuffle=False)
    test_set = load_split(data_dir / "test", shuffle=False)
    image_cat = train_set.class_names
    print(image_cat)
    return train_set, validation_set, test_set, image_cat


def main():
    """Download the photos and build the dataset in the data folder."""
    flowers_data = download_flowers_data()
    build_dataset(flowers_data)


if __name__ == "__main__":
    main()