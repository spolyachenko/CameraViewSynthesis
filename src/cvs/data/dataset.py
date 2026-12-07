"""Dataset, preprocessing cache builder, and deterministic train/val split."""

from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset

from cvs.config import (
    CACHE_DIR,
    CAMERA_NAMES,
    TRAIN_DIR,
    TS_LIST,
    VIEWS_PER_SAMPLE,
    make_default_transforms,
)
from cvs.data.projections import build_lidar_projections


def preprocess_dataset(
    train_dir: Path = TRAIN_DIR,
    cache_dir: Path = CACHE_DIR,
    transforms: nn.Sequential | None = None,
    device: torch.device | None = None,
    skip_existing: bool = True,
    backend: str = "baseline",
) -> int:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transforms = transforms if transforms is not None else make_default_transforms()
    cache_dir.mkdir(parents=True, exist_ok=True)

    processed = 0
    for path in sorted(p for p in train_dir.iterdir() if p.is_dir()):
        cache_sample = cache_dir / path.name
        if skip_existing and cache_sample.exists() and list(cache_sample.glob("trg_*.pt")):
            continue
        build_lidar_projections(
            sample_path=path,
            device=device,
            transforms=transforms,
            cache_dir=cache_dir,
            backend=backend,
        )
        processed += 1
    return processed


class LidarImgDataset(Dataset):
    """Cached 6-channel LiDAR projection -> 3-channel RGB target dataset.

    Each sample directory yields 13 views: 6 cameras at t0, 6 cameras at t1,
    and 1 target camera view.
    """

    def __init__(
        self,
        sample_path: Path = TRAIN_DIR,
        cache_path: Path = CACHE_DIR,
        transforms: nn.Sequential | None = None,
    ) -> None:
        super().__init__()
        self.src_img_dir = sorted(p for p in Path(sample_path).iterdir() if p.is_dir())
        self.cache_path = Path(cache_path)
        self.transforms = transforms

    def __len__(self) -> int:
        return len(self.src_img_dir) * VIEWS_PER_SAMPLE

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample_dir = self.src_img_dir[index // VIEWS_PER_SAMPLE]
        sample_cache_dir = self.cache_path / sample_dir.name

        local_idx = index % VIEWS_PER_SAMPLE
        ts = TS_LIST[local_idx // len(CAMERA_NAMES)]
        if local_idx == VIEWS_PER_SAMPLE - 1:
            cam_name = next(iter((sample_dir / "target").iterdir())).stem
        else:
            cam_name = CAMERA_NAMES[local_idx % len(CAMERA_NAMES)]

        src_img = torch.load(
            sample_cache_dir / f"{cam_name}_{ts}.pt", weights_only=True
        )
        trg_img = torch.load(
            sample_cache_dir / f"trg_{cam_name}_{ts}.pt", weights_only=True
        )

        if self.transforms is not None:
            src_img = self.transforms(src_img)
            trg_img = self.transforms(trg_img)

        return src_img, trg_img


def train_val_split(
    dataset: LidarImgDataset,
    seed: int | None = None,
    train_sz: float = 0.8,
    batch_size: int = 1,
    num_workers: int = 4,
    pin_memory: bool = False,
    persistent_workers: bool = False,
) -> tuple[DataLoader, DataLoader]:
    """Split dataset at the sample level so views of one scene never leak across splits."""
    g = torch.Generator()
    if seed is not None:
        g.manual_seed(seed)

    perm = torch.randperm(len(dataset.src_img_dir), generator=g)
    n_train = max(1, int(train_sz * len(perm)))

    train_idx = [
        i
        for s in perm[:n_train].tolist()
        for i in range(s * VIEWS_PER_SAMPLE, (s + 1) * VIEWS_PER_SAMPLE)
    ]
    val_idx = [
        i
        for s in perm[n_train:].tolist()
        for i in range(s * VIEWS_PER_SAMPLE, (s + 1) * VIEWS_PER_SAMPLE)
    ]

    pw = persistent_workers and num_workers > 0
    train_loader = DataLoader(
        Subset(dataset, train_idx),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=pw,
    )
    val_loader = DataLoader(
        Subset(dataset, val_idx),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=pw,
    )
    return train_loader, val_loader
