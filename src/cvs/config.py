"""Centralized paths, dataset constants, and default hyperparameters."""

from pathlib import Path
import torch.nn as nn
from torchvision.transforms import Resize

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "cv_dataset_small"
TRAIN_DIR = DATASET_DIR / "train"
TEST_DIR = DATASET_DIR / "test"
CACHE_DIR = PROJECT_ROOT / "Cached_images"
DEFAULT_CHECKPOINT = PROJECT_ROOT / "best_model.pt"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
BENCHMARKS_DIR = ARTIFACTS_DIR / "benchmarks"
REFERENCE_DIR = ARTIFACTS_DIR / "reference"
TRACES_DIR = ARTIFACTS_DIR / "traces"
MODELS_DIR = ARTIFACTS_DIR / "models"
RUNS_DIR = ARTIFACTS_DIR / "runs"

TS_LIST: tuple[str, ...] = ("t0", "t1", "target")
CAMERA_NAMES: tuple[str, ...] = (
    "front",
    "left_fwd",
    "left_bwd",
    "right_fwd",
    "right_bwd",
    "rear",
)
VIEWS_PER_SAMPLE = len(CAMERA_NAMES) * 2 + 1  # 6 (t0) + 6 (t1) + 1 (target) = 13
IMAGE_SIZE: tuple[int, int] = (512, 512)
DEFAULT_ARCH: dict[str, int] = {"depth": 4, "input_dim": 6}


def make_default_transforms(image_size: tuple[int, int] = IMAGE_SIZE) -> nn.Sequential:
    return nn.Sequential(Resize(size=image_size))
