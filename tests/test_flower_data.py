"""Tests for flower_data.py: split, augmentation and loading."""
import pathlib

import numpy as np

from flower_classifier import flower_data
from tests.conftest import CLASS_NAMES


def test_split_images_sizes_and_no_overlap():
    paths = [pathlib.Path(f"img{i}.jpg") for i in range(20)]
    splits = flower_data.split_images(paths, 0.15, 0.15, seed=1)

    assert len(splits["val"]) == 3
    assert len(splits["test"]) == 3
    assert len(splits["train"]) == 14
    all_paths = splits["val"] + splits["test"] + splits["train"]
    assert sorted(all_paths) == sorted(paths)


def test_split_images_same_seed_gives_same_split():
    paths = [pathlib.Path(f"img{i}.jpg") for i in range(20)]
    first = flower_data.split_images(paths, 0.15, 0.15, seed=1)
    second = flower_data.split_images(paths, 0.15, 0.15, seed=1)
    assert first == second


def test_to_uint8_clips_values():
    result = flower_data.to_uint8(np.array([-10.0, 100.5, 300.0]))
    assert result.dtype == np.uint8
    assert list(result) == [0, 100, 255]


def test_build_augmentation_gives_target_size(cfg):
    augmentation = flower_data.build_augmentation(cfg.data)
    batch = np.zeros((1, 36, 36, 3), dtype=np.float32)
    assert augmentation(batch, training=True).shape == (1, 32, 32, 3)


def test_save_image_skips_file_that_is_not_an_image(tmp_path):
    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("this is not an image")
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    flower_data.save_image(bad_file, out_dir, 2, (36, 36), None, None)
    assert list(out_dir.iterdir()) == []


def test_build_dataset_splits_before_augmentation(cfg, raw_photos):
    data_dir = flower_data.build_dataset(raw_photos, cfg.data)

    for name in CLASS_NAMES:
        train_files = list((data_dir / "train" / name).glob("*"))
        val_files = list((data_dir / "val" / name).glob("*"))
        test_files = list((data_dir / "test" / name).glob("*"))
        # 10 photos: 1 val, 1 test, 8 train (+ 8 augmented copies)
        assert len(val_files) == 1
        assert len(test_files) == 1
        assert len(train_files) == 16
        assert not any("_aug" in f.name for f in val_files + test_files)


def test_load_datasets_returns_three_sets(cfg, raw_photos):
    flower_data.build_dataset(raw_photos, cfg.data)
    train_set, _, _, image_cat = flower_data.load_datasets(cfg.data)

    assert image_cat == CLASS_NAMES
    images, labels = next(iter(train_set))
    assert images.shape[1:] == (32, 32, 3)


def test_download_flowers_data_uses_inner_folder(tmp_path, monkeypatch):
    outer = tmp_path / "flower_photos"
    (outer / "flower_photos").mkdir(parents=True)
    # Fake download: return our folder instead of downloading 230 MB
    monkeypatch.setattr(flower_data.tf.keras.utils, "get_file",
                        lambda *args, **kwargs: str(outer))

    result = flower_data.download_flowers_data("http://fake", "flower_photos")
    assert result == outer / "flower_photos"


def test_main_builds_dataset(cfg, raw_photos, monkeypatch):
    monkeypatch.setattr(flower_data, "download_flowers_data",
                        lambda url, dirname: raw_photos)
    flower_data.main(cfg)
    assert (pathlib.Path(cfg.data.data_dir) / "train" / "daisy").is_dir()
