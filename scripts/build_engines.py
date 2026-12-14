"""Build serialized TensorRT engines under artifacts/models/ (never touches assets/models/)."""

from __future__ import annotations

import argparse
from pathlib import Path
import torch

from cvs.config import DEFAULT_CHECKPOINT, MODELS_DIR
from cvs.deploy import ZeroCopyTensorRTPredictor, build_trt_engine, export_onnx
from cvs.models.unet import load_checkpoint


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export CustomUNet ONNX and build TensorRT engine")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--onnx-out", type=Path, default=MODELS_DIR / "unet_fp32.onnx")
    p.add_argument("--engine-out", type=Path, default=MODELS_DIR / "unet_fp32.engine")
    p.add_argument("--workspace-gb", type=float, default=2.0)
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda")
    model = load_checkpoint(args.checkpoint, device=device)

    print(f"Exporting ONNX -> {args.onnx_out}")
    export_onnx(model, args.onnx_out)

    print(f"Building TensorRT FP32 engine -> {args.engine_out}")
    build_trt_engine(args.onnx_out, args.engine_out, workspace_gb=args.workspace_gb, verbose=args.verbose)

    # Quick numerical sanity check against PyTorch FP32
    predictor = ZeroCopyTensorRTPredictor(args.engine_out, device=device)
    x = torch.randn(1, 6, 512, 512, device=device)
    with torch.inference_mode():
        ref = model(x)
        out = predictor(x)
    torch.cuda.synchronize(device)
    mean_abs = (out - ref).abs().mean().item()
    max_abs = (out - ref).abs().max().item()
    print(f"Verification vs PyTorch FP32: mean_abs={mean_abs:.7f}, max_abs={max_abs:.7f}")


if __name__ == "__main__":
    main()
