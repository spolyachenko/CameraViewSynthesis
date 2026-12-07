"""CLI entrypoint for running inference and visualizing predictions."""

import argparse
from pathlib import Path
import torch

from cvs.config import DEFAULT_CHECKPOINT, TEST_DIR, TRAIN_DIR, make_default_transforms
from cvs.data.projections import PROJECTION_BACKENDS
from cvs.engine.predictor import visualize
from cvs.models.unet import load_checkpoint


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run inference on dataset samples")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--split", choices=("train", "test"), default="train")
    p.add_argument("--sample", type=Path, default=None, help="Explicit sample directory")
    p.add_argument("--backend", choices=sorted(PROJECTION_BACKENDS), default="baseline")
    p.add_argument("--limit", type=int, default=1)
    p.add_argument("--save-dir", type=Path, default=None, help="Save figures instead of showing GUI")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transforms = make_default_transforms()
    model = load_checkpoint(args.checkpoint, device=device)

    if args.sample is not None:
        samples = [args.sample]
    else:
        root = TRAIN_DIR if args.split == "train" else TEST_DIR
        samples = sorted(p for p in root.iterdir() if p.is_dir())[: args.limit]

    for sample_path in samples:
        save_path = args.save_dir / f"{sample_path.name}.png" if args.save_dir else None
        visualize(
            model=model,
            sample_path=sample_path,
            device=device,
            transforms=transforms,
            backend=args.backend,
            save_path=save_path,
        )


if __name__ == "__main__":
    main()
