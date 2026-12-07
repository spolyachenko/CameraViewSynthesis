"""CLI entrypoint for building/verifying the Cached_images tensor cache."""

import argparse
from pathlib import Path
import torch

from cvs.config import CACHE_DIR, TRAIN_DIR, make_default_transforms
from cvs.data.dataset import preprocess_dataset
from cvs.data.projections import PROJECTION_BACKENDS


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Preprocess LiDAR + camera views into Cached_images")
    p.add_argument("--train-dir", type=Path, default=TRAIN_DIR)
    p.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    p.add_argument("--backend", choices=sorted(PROJECTION_BACKENDS), default="baseline")
    p.add_argument("--overwrite", action="store_true", help="Recompute already cached samples")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n = preprocess_dataset(
        train_dir=args.train_dir,
        cache_dir=args.cache_dir,
        transforms=make_default_transforms(),
        device=device,
        skip_existing=not args.overwrite,
        backend=args.backend,
    )
    print(f"Preprocessed {n} sample(s) using backend={args.backend!r}.")


if __name__ == "__main__":
    main()
