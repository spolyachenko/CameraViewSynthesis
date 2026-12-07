"""Unit tests for LidarImgDataset and sample-level train/val splitting."""

import unittest

from cvs.config import CACHE_DIR, TRAIN_DIR, VIEWS_PER_SAMPLE, make_default_transforms
from cvs.data.dataset import LidarImgDataset, train_val_split


class TestDataset(unittest.TestCase):
    def test_dataset_length_and_sample_shapes(self) -> None:
        ds = LidarImgDataset(
            sample_path=TRAIN_DIR,
            cache_path=CACHE_DIR,
            transforms=make_default_transforms(),
        )
        n_dirs = sum(1 for p in TRAIN_DIR.iterdir() if p.is_dir())
        self.assertEqual(len(ds), n_dirs * VIEWS_PER_SAMPLE)

        src, trg = ds[0]
        self.assertEqual(tuple(src.shape), (6, 512, 512))
        self.assertEqual(tuple(trg.shape), (3, 512, 512))

        src_last, trg_last = ds[VIEWS_PER_SAMPLE - 1]
        self.assertEqual(tuple(src_last.shape), (6, 512, 512))
        self.assertEqual(tuple(trg_last.shape), (3, 512, 512))

    def test_train_val_split_no_scene_leakage(self) -> None:
        ds = LidarImgDataset(sample_path=TRAIN_DIR, cache_path=CACHE_DIR)
        train_loader, val_loader = train_val_split(
            ds, seed=42, batch_size=1, num_workers=0
        )

        train_scenes = {idx // VIEWS_PER_SAMPLE for idx in train_loader.dataset.indices}
        val_scenes = {idx // VIEWS_PER_SAMPLE for idx in val_loader.dataset.indices}

        self.assertEqual(len(train_scenes & val_scenes), 0)
        self.assertEqual(len(train_scenes) + len(val_scenes), len(ds.src_img_dir))

        # Verify determinism with identical seed
        train_loader_2, val_loader_2 = train_val_split(
            ds, seed=42, batch_size=1, num_workers=0
        )
        self.assertEqual(train_loader.dataset.indices, train_loader_2.dataset.indices)
        self.assertEqual(val_loader.dataset.indices, val_loader_2.dataset.indices)


if __name__ == "__main__":
    unittest.main()
