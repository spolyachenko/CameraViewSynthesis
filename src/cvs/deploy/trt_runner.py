"""Zero-copy TensorRT 11.5 predictor binding PyTorch CUDA tensor pointers directly."""

from __future__ import annotations

from pathlib import Path
import tensorrt as trt
import torch
import torch.nn as nn

_TRT_TO_TORCH_DTYPE: dict[trt.DataType, torch.dtype] = {
    trt.float32: torch.float32,
    trt.float16: torch.float16,
    trt.int32: torch.int32,
    trt.int8: torch.int8,
    trt.uint8: torch.uint8,
}


class ZeroCopyTensorRTPredictor(nn.Module):
    """Execute a serialized TensorRT engine directly on PyTorch CUDA tensors (zero host copy)."""

    def __init__(self, engine_path: Path | str, device: torch.device | None = None) -> None:
        super().__init__()
        self.engine_path = Path(engine_path)
        self.device = device or torch.device("cuda")
        if self.device.type != "cuda":
            raise ValueError("ZeroCopyTensorRTPredictor requires a CUDA device")

        self._logger = trt.Logger(trt.Logger.ERROR)
        self._runtime = trt.Runtime(self._logger)
        self.engine = self._runtime.deserialize_cuda_engine(self.engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {self.engine_path}")

        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("Failed to create TensorRT execution context")

        inputs: list[str] = []
        outputs: list[str] = []
        for idx in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(idx)
            mode = self.engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                inputs.append(name)
            elif mode == trt.TensorIOMode.OUTPUT:
                outputs.append(name)
        if len(inputs) != 1 or len(outputs) != 1:
            raise RuntimeError(f"Expected 1 input and 1 output tensor, got {inputs} -> {outputs}")

        self.input_name = inputs[0]
        self.output_name = outputs[0]
        self.input_shape = tuple(int(d) for d in self.engine.get_tensor_shape(self.input_name))
        self.output_shape = tuple(int(d) for d in self.engine.get_tensor_shape(self.output_name))
        self.input_dtype = _TRT_TO_TORCH_DTYPE[self.engine.get_tensor_dtype(self.input_name)]
        self.output_dtype = _TRT_TO_TORCH_DTYPE[self.engine.get_tensor_dtype(self.output_name)]
        self._output_buf = torch.empty(self.output_shape, dtype=self.output_dtype, device=self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.device != self.device:
            x = x.to(self.device)
        if x.dtype != self.input_dtype:
            x = x.to(self.input_dtype)
        if not x.is_contiguous():
            x = x.contiguous()
        if tuple(x.shape) != self.input_shape:
            raise ValueError(f"Expected input shape {self.input_shape}, got {tuple(x.shape)}")

        self.context.set_tensor_address(self.input_name, x.data_ptr())
        self.context.set_tensor_address(self.output_name, self._output_buf.data_ptr())
        stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
        if not self.context.execute_async_v3(stream_ptr):
            raise RuntimeError("TensorRT execute_async_v3 failed")
        return self._output_buf
