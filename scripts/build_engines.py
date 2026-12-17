"""Build serialized TensorRT engines under artifacts/models/ (never touches assets/models/)."""

from __future__ import annotations

import argparse
from pathlib import Path
import torch

from cvs.config import DEFAULT_CHECKPOINT, MODELS_DIR, REFERENCE_DIR
from cvs.deploy import ZeroCopyTensorRTPredictor, build_trt_engine, export_onnx
from cvs.models.unet import load_checkpoint, prepare_fp16_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export CustomUNet ONNX and build TensorRT engine")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    p.add_argument("--onnx-out", type=Path, default=None)
    p.add_argument("--engine-out", type=Path, default=None)
    p.add_argument("--workspace-gb", type=float, default=2.0)
    p.add_argument("--opt-level", type=int, default=3)
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda")
    onnx_out = args.onnx_out or (MODELS_DIR / f"unet_{args.precision}.onnx")
    engine_out = args.engine_out or (MODELS_DIR / f"unet_{args.precision}.engine")

    ref_model = load_checkpoint(args.checkpoint, device=device)
    if args.precision == "fp16":
        export_model = prepare_fp16_model(ref_model, scale=16.0, channels_last=False, fp16_io=True)
        in_dtype = torch.float16
        use_dynamo = True
        opset = 21
    else:
        export_model = ref_model
        in_dtype = torch.float32
        use_dynamo = False
        opset = 19

    print(f"Exporting {args.precision.upper()} ONNX -> {onnx_out}")
    export_onnx(export_model, onnx_out, input_dtype=in_dtype, opset=opset, dynamo=use_dynamo)
    del export_model
    torch.cuda.empty_cache()

    print(f"Building TensorRT {args.precision.upper()} engine -> {engine_out}")
    build_trt_engine(
        onnx_out, engine_out, workspace_gb=args.workspace_gb, opt_level=args.opt_level, verbose=args.verbose
    )

    predictor = ZeroCopyTensorRTPredictor(engine_out, device=device)
    ref_proj_path = REFERENCE_DIR / "baseline_proj_sample0.pt"
    if ref_proj_path.exists():
        x = torch.load(ref_proj_path, map_location=device, weights_only=True)
        if x.dim() == 3:
            x = x.unsqueeze(0)
    else:
        x = torch.randn(1, 6, 512, 512, device=device)

    with torch.inference_mode():
        ref = ref_model(x)
        out = predictor(x).float()
    torch.cuda.synchronize(device)
    finite = bool(torch.isfinite(out).all().item())
    mean_abs = (out - ref).abs().mean().item()
    max_abs = (out - ref).abs().max().item()
    print(f"Verification vs PyTorch FP32: finite={finite}, mean_abs={mean_abs:.7f}, max_abs={max_abs:.7f}")


if __name__ == "__main__":
    main()
