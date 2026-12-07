"""CLI entrypoint for training CustomUNet."""

import argparse
import os
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

os.environ.setdefault("TMPDIR", "/tmp")

from cvs.config import (
    CACHE_DIR,
    DEFAULT_CHECKPOINT,
    RUNS_DIR,
    TRAIN_DIR,
    make_default_transforms,
)
from cvs.data.dataset import LidarImgDataset, preprocess_dataset, train_val_split
from cvs.engine.trainer import resume_checkpoint, train_and_log_model
from cvs.models.unet import CustomUNet


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train CustomUNet on cached LiDAR projections")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--log-dir", type=Path, default=RUNS_DIR / "scratch_unet_l1")
    p.add_argument("--skip-preprocess", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    transforms = make_default_transforms()
    if not args.skip_preprocess:
        print("Checking cache / preprocessing dataset...")
        n = preprocess_dataset(
            train_dir=TRAIN_DIR,
            cache_dir=CACHE_DIR,
            transforms=transforms,
            device=device,
        )
        print(f"Preprocessing done ({n} new samples cached).")

    dataset = LidarImgDataset(
        sample_path=TRAIN_DIR,
        cache_path=CACHE_DIR,
        transforms=transforms,
    )
    train_loader, val_loader = train_val_split(
        dataset,
        seed=args.seed,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    print(f"DataLoaders ready: train={len(train_loader)} batches, val={len(val_loader)} batches")

    model = CustomUNet(depth=4, input_dim=6).to(device)
    optimizer = torch.optim.Adam(params=model.parameters(), lr=args.lr)
    criterion = nn.L1Loss()

    start_epoch = 0
    best_val_loss = None
    if args.checkpoint.exists():
        start_epoch, best_val_loss = resume_checkpoint(
            args.checkpoint, model, optimizer, device=device
        )
        print(f"Resumed from {args.checkpoint} (epoch {start_epoch}, best val L1: {best_val_loss})")

    args.log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(args.log_dir))
    try:
        train_and_log_model(
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            writer=writer,
            num_epochs=args.epochs,
            start_epoch=start_epoch,
            best_val_loss=best_val_loss,
            checkpoint_path=args.checkpoint,
        )
    finally:
        writer.close()


if __name__ == "__main__":
    main()
