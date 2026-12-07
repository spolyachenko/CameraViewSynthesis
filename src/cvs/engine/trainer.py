"""Reusable training and validation engine."""

from pathlib import Path
from typing import TYPE_CHECKING
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from cvs.config import DEFAULT_ARCH, DEFAULT_CHECKPOINT

if TYPE_CHECKING:
    from torch.utils.tensorboard import SummaryWriter


def train_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    sample_count = 0

    for x, trg in loader:
        x = x.to(device)
        trg = trg.to(device)

        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output, trg)
        loss.backward()
        optimizer.step()

        batch_size = x.size(0)
        sample_count += batch_size
        total_loss += loss.item() * batch_size

    return total_loss / max(sample_count, 1)


def validate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None = None,
) -> float:
    """Compute exact pixel-weighted mean L1 loss over ``loader``."""
    model.eval()
    criterion = nn.L1Loss(reduction="sum")
    total_error = 0.0
    total_elements = 0

    with torch.no_grad():
        for i, (x, trg) in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            x = x.to(device)
            trg = trg.to(device)
            output = model(x)
            total_error += criterion(output, trg).item()
            total_elements += trg.numel()

    return total_error / max(total_elements, 1)


def save_checkpoint(
    path: Path | str,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    train_loss: float,
    val_loss: float,
    arch: dict[str, int] | None = None,
) -> None:
    checkpoint = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "val_loss": val_loss,
        "train_loss": train_loss,
        "arch": arch or DEFAULT_ARCH,
    }
    torch.save(checkpoint, path)


def resume_checkpoint(
    path: Path | str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    device: torch.device | None = None,
) -> tuple[int, float | None]:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return int(ckpt.get("epoch", -1)) + 1, ckpt.get("val_loss")


def train_and_log_model(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    writer: "SummaryWriter",
    num_epochs: int = 30,
    start_epoch: int = 0,
    best_val_loss: float | None = None,
    checkpoint_path: Path | str = DEFAULT_CHECKPOINT,
) -> float | None:
    for epoch in range(start_epoch, num_epochs):
        print(f"\n--- Epoch {epoch + 1}/{num_epochs} ---")
        train_loss = train_epoch(model, optimizer, criterion, train_loader, device)
        val_loss = validate(model, val_loader, device)
        print(f"  Train L1: {train_loss:.5f} | Val L1: {val_loss:.5f}")

        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.flush()

        if best_val_loss is None or val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                path=checkpoint_path,
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                train_loss=train_loss,
                val_loss=val_loss,
            )
            print(f"  [Checkpoint] Saved new best model ({val_loss:.5f}) -> {checkpoint_path}")

    return best_val_loss
