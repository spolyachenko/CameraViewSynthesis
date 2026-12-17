"""ONNX export and strongly-typed TensorRT 11.5 engine builder."""

from __future__ import annotations

from pathlib import Path
import time

import tensorrt as trt
import torch
import torch.nn as nn


def export_onnx(
    model: nn.Module,
    onnx_path: Path | str,
    input_shape: tuple[int, int, int, int] = (1, 6, 512, 512),
    input_dtype: torch.dtype = torch.float32,
    opset: int = 21,
    dynamo: bool = True,
) -> Path:
    """Export ``model`` to a static-shape ONNX graph for TensorRT compilation."""
    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    model.eval()
    dummy = torch.randn(input_shape, dtype=input_dtype, device=device)

    with torch.inference_mode():
        if dynamo:
            torch.onnx.export(
                model,
                (dummy,),
                str(onnx_path),
                input_names=["input"],
                output_names=["output"],
                opset_version=opset,
                dynamo=True,
                external_data=False,
            )
        else:
            torch.onnx.export(
                model,
                (dummy,),
                str(onnx_path),
                input_names=["input"],
                output_names=["output"],
                opset_version=opset,
                do_constant_folding=True,
                dynamo=False,
            )
    return onnx_path


def build_trt_engine(
    onnx_path: Path | str,
    engine_path: Path | str,
    workspace_gb: float = 2.0,
    opt_level: int = 3,
    verbose: bool = False,
) -> Path:
    """Compile an ONNX model into a strongly-typed TensorRT 11.5 serialized engine."""
    onnx_path = Path(onnx_path)
    engine_path = Path(engine_path)
    engine_path.parent.mkdir(parents=True, exist_ok=True)

    severity = trt.Logger.INFO if verbose else trt.Logger.WARNING
    logger = trt.Logger(severity)
    builder = trt.Builder(logger)
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, logger)

    if not parser.parse_from_file(str(onnx_path)):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"ONNX parse failed for {onnx_path}:\n" + "\n".join(errors))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
    config.builder_optimization_level = opt_level

    t0 = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    elapsed_s = time.perf_counter() - t0
    if serialized is None:
        raise RuntimeError(f"TensorRT build_serialized_network failed for {onnx_path}")

    engine_path.write_bytes(bytes(serialized))
    size_mb = engine_path.stat().st_size / (1024**2)
    print(f"Built TensorRT engine -> {engine_path} ({size_mb:.1f} MB, {elapsed_s:.1f} s)")
    return engine_path
