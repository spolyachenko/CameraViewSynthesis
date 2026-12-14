"""Unit tests for zero-copy TensorRT deployment."""

import unittest
import torch

from cvs.config import DEFAULT_CHECKPOINT, MODELS_DIR, REFERENCE_DIR
from cvs.models.unet import load_checkpoint


class TestDeploy(unittest.TestCase):
    def test_trt_fp32_matches_pytorch_reference(self) -> None:
        engine_path = MODELS_DIR / "unet_fp32.engine"
        if not torch.cuda.is_available() or not engine_path.exists():
            self.skipTest("CUDA or artifacts/models/unet_fp32.engine unavailable")

        from cvs.deploy import ZeroCopyTensorRTPredictor

        device = torch.device("cuda")
        ref_x = torch.load(REFERENCE_DIR / "baseline_proj_sample0.pt", map_location=device, weights_only=True)
        if ref_x.dim() == 3:
            ref_x = ref_x.unsqueeze(0)

        model = load_checkpoint(DEFAULT_CHECKPOINT, device=device)
        predictor = ZeroCopyTensorRTPredictor(engine_path, device=device)

        with torch.inference_mode():
            ref = model(ref_x)
            out = predictor(ref_x)
        torch.cuda.synchronize(device)

        self.assertEqual(tuple(out.shape), tuple(ref.shape))
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.isfinite(out).all().item())
        mean_abs = (out - ref).abs().mean().item()
        max_abs = (out - ref).abs().max().item()
        self.assertLess(mean_abs, 1e-5, f"TRT FP32 mean_abs={mean_abs}")
        self.assertLess(max_abs, 1e-4, f"TRT FP32 max_abs={max_abs}")


if __name__ == "__main__":
    unittest.main()
