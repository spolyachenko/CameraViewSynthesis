"""Unit tests for CustomUNet architecture and checkpoint loading."""

import unittest
import torch

from cvs.config import DEFAULT_CHECKPOINT
from cvs.models.unet import CustomUNet, load_checkpoint


class TestCustomUNet(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def test_forward_shape(self) -> None:
        model = CustomUNet(depth=4, input_dim=6).to(self.device).eval()
        x = torch.randn(1, 6, 512, 512, device=self.device)
        with torch.no_grad():
            y = model(x)
        self.assertEqual(tuple(y.shape), (1, 3, 512, 512))
        self.assertTrue(torch.isfinite(y).all())

    def test_load_checkpoint_and_determinism(self) -> None:
        self.assertTrue(DEFAULT_CHECKPOINT.exists(), f"Missing {DEFAULT_CHECKPOINT}")
        model = load_checkpoint(DEFAULT_CHECKPOINT, device=self.device)
        x = torch.randn(1, 6, 512, 512, device=self.device)
        with torch.no_grad():
            y1 = model(x)
            y2 = model(x)
        self.assertEqual(tuple(y1.shape), (1, 3, 512, 512))
        self.assertTrue(torch.equal(y1, y2))


if __name__ == "__main__":
    unittest.main()
