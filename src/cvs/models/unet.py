"""Custom U-Net architecture for sparse LiDAR projection to dense RGB synthesis."""

from __future__ import annotations

import copy
from pathlib import Path
import torch
import torch.nn as nn
from timm.layers.drop import DropPath

from cvs.config import DEFAULT_ARCH, DEFAULT_CHECKPOINT


class ResidualBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        drop_chance: float = 0.2,
        layer_scale_init_value: float = 1e-6,
    ) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(min(32, in_channels // 8), in_channels, eps=1e-6)
        self.gelu = nn.GELU()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.gamma = (
            nn.Parameter(layer_scale_init_value * torch.ones(out_channels), requires_grad=True)
            if layer_scale_init_value > 0
            else None
        )
        self.drop_path = DropPath(drop_chance) if drop_chance > 0.0 else nn.Identity()
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        x = self.gelu(self.conv1(x))
        x = self.gelu(self.conv2(x))
        if self.gamma is not None:
            x = x * self.gamma.view(1, -1, 1, 1)
        return self.skip(residual) + self.drop_path(x)


class ReSampler(nn.Module):
    def __init__(self, num_channels: int, direction: str = "down") -> None:
        super().__init__()
        self.norm = nn.GroupNorm(min(32, num_channels // 8), num_channels, eps=1e-6)
        self.resample = (
            nn.Conv2d(num_channels, num_channels, kernel_size=3, stride=2, padding=1)
            if direction == "down"
            else nn.ConvTranspose2d(num_channels, num_channels // 2, 2, 2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.resample(self.norm(x))


class CustomUNet(nn.Module):
    def __init__(self, depth: int = 4, input_dim: int = 6) -> None:
        super().__init__()
        self.depth = depth
        self.input_dim = input_dim

        self.stem = nn.Conv2d(input_dim, 32, kernel_size=7, padding=3)

        self.contracting_blocks = nn.ModuleList()
        self.downsamplers = nn.ModuleList()
        last_dim = 32
        for _ in range(depth):
            self.contracting_blocks.append(ResidualBlock(last_dim, last_dim * 2))
            self.downsamplers.append(ReSampler(last_dim * 2, direction="down"))
            last_dim *= 2

        self.inv_bottleneck = ResidualBlock(last_dim, last_dim * 2)
        last_dim *= 2

        self.upsamplers = nn.ModuleList()
        self.expanding_blocks = nn.ModuleList()
        for _ in range(depth):
            self.upsamplers.append(ReSampler(last_dim, direction="up"))
            self.expanding_blocks.append(ResidualBlock(last_dim, last_dim // 2))
            last_dim //= 2

        self.head = nn.Conv2d(last_dim, 3, kernel_size=7, padding=3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)

        skip_connections = []
        for i in range(self.depth):
            x = self.contracting_blocks[i](x)
            skip_connections.append(x)
            x = self.downsamplers[i](x)

        x = self.inv_bottleneck(x)

        for i in range(self.depth):
            x = self.upsamplers[i](x)
            x = torch.cat([x, skip_connections[self.depth - i - 1]], dim=1)
            x = self.expanding_blocks[i](x)

        return self.head(x)


class _PureFP16ReSampler(nn.Module):
    """All-FP16 ReSampler (native FP16 GroupNorm + Tensor Core Conv/ConvTranspose)."""

    def __init__(self, src: ReSampler) -> None:
        super().__init__()
        self.norm = copy.deepcopy(src.norm).half()
        self.resample = copy.deepcopy(src.resample).half()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.resample(self.norm(x))


class _PureFP16ResidualBlock(nn.Module):
    """All-FP16 ResidualBlock with optional exact power-of-2 conv2/output scaling.

    Because GroupNorm is scale-invariant (and 32 groups over 1024 concatenated channels never
    cross the 512|512 split), dividing overflowing bottleneck outputs by 16 keeps every block
    boundary, GroupNorm, Concat, and skip conv in pure FP16 without retraining.
    """

    def __init__(self, src: ResidualBlock, conv2_scale: float = 1.0, out_scale: float = 1.0) -> None:
        super().__init__()
        self.conv2_scale = float(conv2_scale)
        self.norm = copy.deepcopy(src.norm).half()
        self.gelu = nn.GELU()
        self.conv1 = copy.deepcopy(src.conv1).half()

        conv2 = copy.deepcopy(src.conv2).float()
        if conv2_scale != 1.0:
            with torch.no_grad():
                conv2.weight.div_(conv2_scale)
                if conv2.bias is not None:
                    conv2.bias.div_(conv2_scale)
        self.conv2 = conv2.half()

        if isinstance(src.skip, nn.Conv2d):
            skip = copy.deepcopy(src.skip).float()
            if out_scale != 1.0:
                with torch.no_grad():
                    skip.weight.div_(out_scale)
                    if skip.bias is not None:
                        skip.bias.div_(out_scale)
            self.skip: nn.Module = skip.half()
        else:
            self.skip = nn.Identity()

        if src.gamma is not None:
            g = src.gamma.detach().clone().float().view(1, -1, 1, 1) / out_scale
            self.gamma: nn.Parameter | None = nn.Parameter(
                g if conv2_scale != 1.0 else g.half(), requires_grad=False
            )
        else:
            self.gamma = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.gelu(self.conv1(self.norm(x)))
        if self.conv2_scale != 1.0:
            h = self.gelu(self.conv2(h).float() * self.conv2_scale)
            if self.gamma is not None:
                h = h * self.gamma
            h = h.half()
        else:
            h = self.gelu(self.conv2(h))
            if self.gamma is not None:
                h = h * self.gamma
        return self.skip(x) + h


class FP16CustomUNet(nn.Module):
    """All-FP16 CustomUNet using exact scale-invariant bottleneck propagation.

    - All 17 GroupNorms, all 4 Concats, all skips, and all block boundaries run in pure FP16.
    - Only the 5 deep conv2 layers that exceed 45k promote conv2 -> GELU -> gamma to FP32.
    - Exports cleanly via ``torch.onnx.export(..., dynamo=True, opset_version=21)`` to native
      ONNX ``GroupNormalization`` + ``Gelu`` for strongly-typed TensorRT 11.5 FP16.
    """

    def __init__(
        self,
        src: CustomUNet,
        scale: float = 16.0,
        channels_last: bool = False,
        fp16_io: bool = False,
    ) -> None:
        super().__init__()
        if src.depth != 4:
            raise ValueError(f"FP16CustomUNet scale schedule expects depth=4, got {src.depth}")
        self.depth = src.depth
        self.input_dim = src.input_dim
        self.channels_last = channels_last
        self.fp16_io = fp16_io
        self.stem = copy.deepcopy(src.stem).half()

        self.contracting_blocks = nn.ModuleList(
            [
                _PureFP16ResidualBlock(src.contracting_blocks[0]),
                _PureFP16ResidualBlock(src.contracting_blocks[1]),
                _PureFP16ResidualBlock(src.contracting_blocks[2], conv2_scale=scale, out_scale=1.0),
                _PureFP16ResidualBlock(src.contracting_blocks[3], conv2_scale=scale, out_scale=scale),
            ]
        )
        self.downsamplers = nn.ModuleList([_PureFP16ReSampler(src.downsamplers[i]) for i in range(4)])
        self.inv_bottleneck = _PureFP16ResidualBlock(src.inv_bottleneck, conv2_scale=scale, out_scale=scale)
        self.upsamplers = nn.ModuleList([_PureFP16ReSampler(src.upsamplers[i]) for i in range(4)])

        # expanding_blocks[0] receives cat([up0 (unscaled), skip3 (already /scale)])
        eb0 = _PureFP16ResidualBlock(src.expanding_blocks[0], conv2_scale=scale, out_scale=scale)
        assert isinstance(eb0.skip, nn.Conv2d) and isinstance(src.expanding_blocks[0].skip, nn.Conv2d)
        half_c = eb0.skip.in_channels // 2
        with torch.no_grad():
            eb0.skip.weight[:, half_c:].copy_(src.expanding_blocks[0].skip.weight[:, half_c:].half())

        self.expanding_blocks = nn.ModuleList(
            [
                eb0,
                _PureFP16ResidualBlock(src.expanding_blocks[1], conv2_scale=scale, out_scale=1.0),
                _PureFP16ResidualBlock(src.expanding_blocks[2]),
                _PureFP16ResidualBlock(src.expanding_blocks[3]),
            ]
        )
        self.head = copy.deepcopy(src.head).half()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.fp16_io:
            x = x.half()
        if self.channels_last and x.is_cuda:
            x = x.to(memory_format=torch.channels_last)
        x = self.stem(x)

        skip_connections: list[torch.Tensor] = []
        for i in range(self.depth):
            x = self.contracting_blocks[i](x)
            skip_connections.append(x)
            x = self.downsamplers[i](x)

        x = self.inv_bottleneck(x)

        for i in range(self.depth):
            x = self.upsamplers[i](x)
            x = torch.cat([x, skip_connections[self.depth - i - 1]], dim=1)
            x = self.expanding_blocks[i](x)

        y = self.head(x)
        return y if self.fp16_io else y.float()


def prepare_fp16_model(
    model: CustomUNet,
    scale: float = 16.0,
    channels_last: bool = True,
    fp16_io: bool = False,
) -> FP16CustomUNet:
    """Create an overflow-free all-FP16 inference copy without altering checkpoints on disk."""
    device = next(model.parameters()).device
    use_cl = channels_last and device.type == "cuda"
    fp16_model = FP16CustomUNet(model, scale=scale, channels_last=use_cl, fp16_io=fp16_io).eval()
    if use_cl:
        fp16_model = fp16_model.to(device=device, memory_format=torch.channels_last)
    else:
        fp16_model = fp16_model.to(device=device)
    return fp16_model


def load_checkpoint(path: Path | str = DEFAULT_CHECKPOINT, device: torch.device | None = None) -> CustomUNet:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(path, map_location=device, weights_only=True)
    arch = ckpt.get("arch") or DEFAULT_ARCH
    model = CustomUNet(**arch).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model
