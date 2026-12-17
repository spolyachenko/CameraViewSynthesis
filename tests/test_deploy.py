"""Unit tests for FP16 model preparation and zero-copy TensorRT deployment."""

import unittest
import torch

from cvs.config import DEFAULT_CHECKPOINT, MODELS_DIR, REFERENCE_DIR
from cvs.models.unet import load_checkpoint, prepare_fp16_model


class TestDeploy(unittest.TestCase):
    def _load_ref_input(self, device: torch.device) -> torch.Tensor:
        ref_x = torch.load(REFERENCE_DIR / "baseline_proj_sample0.pt", map_location=device, weights_only=True)
        return ref_x.unsqueeze(0) if ref_x.dim() == 3 else ref_x

    def test_prepare_fp16_model_matches_fp32(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

        device = torch.device("cuda")
        ref_x = self._load_ref_input(device)
        model_fp32 = load_checkpoint(DEFAULT_CHECKPOINT, device=device)
        model_fp16 = prepare_fp16_model(model_fp32, scale=16.0, channels_last=True)

        with torch.inference_mode():
            ref = model_fp32(ref_x)
            out = model_fp16(ref_x)
        torch.cuda.synchronize(device)

        self.assertEqual(tuple(out.shape), tuple(ref.shape))
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.isfinite(out).all().item())
        self.assertLess((out - ref).abs().mean().item(), 5e-4)

    def test_trt_fp32_matches_pytorch_reference(self) -> None:
        engine_path = MODELS_DIR / "unet_fp32.engine"
        if not torch.cuda.is_available() or not engine_path.exists():
            self.skipTest("CUDA or artifacts/models/unet_fp32.engine unavailable")

        from cvs.deploy import ZeroCopyTensorRTPredictor

        device = torch.device("cuda")
        ref_x = self._load_ref_input(device)
        model = load_checkpoint(DEFAULT_CHECKPOINT, device=device)
        predictor = ZeroCopyTensorRTPredictor(engine_path, device=device)

        with torch.inference_mode():
            ref = model(ref_x)
            out = predictor(ref_x)
        torch.cuda.synchronize(device)

        self.assertEqual(tuple(out.shape), tuple(ref.shape))
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.isfinite(out).all().item())
        self.assertLess((out - ref).abs().mean().item(), 1e-5)
        self.assertLess((out - ref).abs().max().item(), 1e-4)

    def test_trt_fp16_matches_pytorch_reference(self) -> None:
        engine_path = MODELS_DIR / "unet_fp16.engine"
        if not torch.cuda.is_available() or not engine_path.exists():
            self.skipTest("CUDA or artifacts/models/unet_fp16.engine unavailable")

        from cvs.deploy import ZeroCopyTensorRTPredictor

        device = torch.device("cuda")
        ref_x = self._load_ref_input(device)
        model = load_checkpoint(DEFAULT_CHECKPOINT, device=device)
        predictor = ZeroCopyTensorRTPredictor(engine_path, device=device)

        with torch.inference_mode():
            ref = model(ref_x)
            out = predictor(ref_x)
        torch.cuda.synchronize(device)

        self.assertEqual(tuple(out.shape), tuple(ref.shape))
        self.assertIn(out.dtype, (torch.float16, torch.float32))
        self.assertTrue(torch.isfinite(out).all().item())
        self.assertLess((out.float() - ref).abs().mean().item(), 1e-3)
        self.assertLess((out.float() - ref).abs().max().item(), 1e-2)


if __name__ == "__main__":
    unittest.main()
