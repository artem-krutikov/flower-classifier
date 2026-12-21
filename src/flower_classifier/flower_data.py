"""Download the flower photos and build the train/val/test dataset."""
import pathlib
import random

import cv2
import hydra
import numpy as np
import tensorflow as tf
from omegaconf import DictConfig
from tensorflow import keras
from tensorflow.keras import layers


def download_flowers_data(url: str, dataset_dirname: str) -> pathlib.Path:
    """Download the flower photos dataset and return its local path."""
    extracted_dir = pathlib.Path(tf.keras.utils.get_file(
        dataset_dirname, origin=url, untar=True))
    # The archive has its own "flower_photos" folder inside,
    # so the class folders can be one level deeper.
    if (extracted_dir / dataset_dirname).is_dir():
        extracted_dir = extracted_dir / dataset_dirname
    print(extracted_dir)
    return extracted_dir


def build_augmentation(data_cfg: DictConfig) -> keras.Sequential:
    """Augmentation for extra train images: rotate, crop, flip, contrast."""
    aug = data_cfg.augmentation
    return keras.Sequential([
        layers.RandomRotation(aug.rotation),
        layers.RandomCrop(data_cfg.height, data_cfg.width),
        layers.RandomFlip(aug.flip),
        layers.RandomContrast(aug.contrast),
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
               copies: int, load_size: tuple,
               center_crop, augmentation) -> None:
    """Save the cropped image and `copies` augmented versions of it."""
    image = cv2.imread(str(image_path))
    if image is None:
        return
    image = cv2.resize(image, load_size)
    batch = np.expand_dims(image, axis=0)

    cropped = to_uint8(center_crop(batch).numpy()[0])
    cv2.imwrite(str(out_dir / image_path.name), cropped)

    for i in range(copies):
        augmented = to_uint8(augmentation(batch, training=True).numpy()[0])
        name = f"{image_path.stem}_aug{i}{image_path.suffix}"
        cv2.imwrite(str(out_dir / name), augmented)


def build_dataset(flowers_data: pathlib.Path,
                  data_cfg: DictConfig) -> pathlib.Path:
    """Split the original photos in train/val/test and save them.

    The split happens BEFORE augmentation and only train images get
    augmented copies. So no copy of a val/test photo is in train.
    """
    output_dir = pathlib.Path(data_cfg.data_dir)
    margin = data_cfg.load_margin
    # cv2.resize wants (width, height)
    load_size = (data_cfg.width + margin, data_cfg.height + margin)
    augmentation = build_augmentation(data_cfg)
    center_crop = layers.CenterCrop(data_cfg.height, data_cfg.width)

    class_dirs = [d for d in flowers_data.iterdir() if d.is_dir()]
    for class_dir in class_dirs:
        splits = split_images(list(class_dir.glob("*")), data_cfg.val_ratio,
                              data_cfg.test_ratio, data_cfg.seed)
        for split_name, image_paths in splits.items():
            out_dir = output_dir / split_name / class_dir.name
            out_dir.mkdir(parents=True, exist_ok=True)
            copies = data_cfg.copies_per_image if split_name == "train" else 0
            for image_path in image_paths:
                save_image(image_path, out_dir, copies, load_size,
                           center_crop, augmentation)
        print(f"{class_dir.name}: done")

    print(f"Dataset saved to {output_dir}")
    return output_dir


def load_split(split_dir: pathlib.Path, data_cfg: DictConfig,
               shuffle: bool):
    """Load one folder (train, val or test) as a dataset."""
    return tf.keras.preprocessing.image_dataset_from_directory(
        split_dir,
        image_size=(data_cfg.height, data_cfg.width),
        batch_size=data_cfg.batch_size,
        shuffle=shuffle,
        seed=data_cfg.seed)


def load_datasets(data_cfg: DictConfig):
    """Load the train, validation and test datasets."""
    data_dir = pathlib.Path(data_cfg.data_dir)
    train_set = load_split(data_dir / "train", data_cfg, shuffle=True)
    validation_set = load_split(data_dir / "val", data_cfg, shuffle=False)
    test_set = load_split(data_dir / "test", data_cfg, shuffle=False)
    image_cat = train_set.class_names
    print(image_cat)
    return train_set, validation_set, test_set, image_cat


@hydra.main(version_base="1.3", config_path="../../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    """Download the photos and build the dataset in the data folder."""
    flowers_data = download_flowers_data(cfg.data.url,
                                         cfg.data.dataset_dirname)
    build_dataset(flowers_data, cfg.data)


if __name__ == "__main__":
    main()
