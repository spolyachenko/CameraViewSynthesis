"""PyTorch inference and visualization utilities."""

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torchvision.io import decode_image

from cvs.config import make_default_transforms
from cvs.data.projections import build_lidar_projections


def tensor_to_rgb(tens: torch.Tensor) -> np.ndarray:
    t = tens.detach().cpu().float()
    if t.dim() == 2:
        t = t.unsqueeze(0)
    if t.size(0) == 1:
        t = t.expand(3, -1, -1)
    t = t.clamp(0, 1).permute(1, 2, 0).numpy()
    return (t * 255.0).astype(np.uint8)


def predict(
    model: nn.Module,
    sample_path: Path,
    device: torch.device,
    transforms: nn.Sequential | None = None,
    backend: str = "baseline",
) -> torch.Tensor:
    transforms = transforms if transforms is not None else make_default_transforms()
    model.eval()
    with torch.no_grad():
        sample_input = build_lidar_projections(
            sample_path=sample_path,
            device=device,
            transforms=transforms,
            backend=backend,
        )
        if sample_input is None:
            raise RuntimeError(f"Preprocessing produced no tensor for {sample_path}")
        out: torch.Tensor = model(sample_input.unsqueeze(0))
        return out.squeeze(0).cpu()


def visualize(
    model: nn.Module,
    sample_path: Path,
    device: torch.device,
    transforms: nn.Sequential | None = None,
    backend: str = "baseline",
    save_path: Path | None = None,
) -> None:
    import matplotlib.pyplot as plt

    transforms = transforms if transforms is not None else make_default_transforms()
    model.eval()
    plt.rcParams["savefig.bbox"] = "tight"

    with torch.no_grad():
        sample_input = build_lidar_projections(
            sample_path=sample_path,
            device=device,
            transforms=transforms,
            backend=backend,
        )
        if sample_input is None:
            raise RuntimeError(f"Preprocessing produced no tensor for {sample_path}")
        out_img = model(sample_input.unsqueeze(0)).squeeze(0).cpu()

        target_dir = sample_path / "target"
        has_target = target_dir.exists() and any(target_dir.iterdir())

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        if has_target:
            cam_name = next(iter(target_dir.iterdir())).stem
            trg_img = transforms(
                decode_image(str(target_dir / f"{cam_name}.jpg")).float() / 255.0
            )
            axes[0, 0].imshow(tensor_to_rgb(trg_img))
            axes[0, 0].set_title("Original")
        else:
            axes[0, 0].set_title("Original (N/A - test split)")
        axes[0, 0].axis("off")

        axes[0, 1].imshow(tensor_to_rgb(sample_input[4]))
        axes[0, 1].set_title("Inverse Depth Map")
        axes[0, 1].axis("off")

        axes[1, 0].imshow(tensor_to_rgb(sample_input[:3]))
        axes[1, 0].set_title("Sampled RGB Projection")
        axes[1, 0].axis("off")

        axes[1, 1].imshow(tensor_to_rgb(out_img))
        axes[1, 1].set_title("Predicted")
        axes[1, 1].axis("off")

        plt.tight_layout()
        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path)
            plt.close(fig)
        else:
            plt.show()
