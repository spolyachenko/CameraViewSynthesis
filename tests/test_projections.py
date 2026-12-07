"""Unit and numerical-equivalence tests for LiDAR projections."""

import json
import unittest
import torch

from cvs.config import DEFAULT_CHECKPOINT, REFERENCE_DIR, TEST_DIR, TRAIN_DIR, make_default_transforms
from cvs.data.projections import build_lidar_projections
from cvs.models.unet import load_checkpoint


class TestProjections(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cls.transforms = make_default_transforms()
        cls.sample0 = sorted(p for p in TEST_DIR.iterdir() if p.is_dir())[0]

    def test_output_invariants(self) -> None:
        out = build_lidar_projections(
            self.sample0,
            device=self.device,
            transforms=self.transforms,
        )
        assert out is not None
        self.assertEqual(tuple(out.shape), (6, 512, 512))
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.isfinite(out).all())

        # Channels: [0:3]=RGB in [0,1], [3]=resized mask in [0,1], [4]=inv_depth >= 0, [5]=intensity in [0,1]
        self.assertGreaterEqual(out[:3].min().item(), -1e-6)
        self.assertLessEqual(out[:3].max().item(), 1.0 + 1e-6)
        self.assertGreaterEqual(out[3].min().item(), -1e-6)
        self.assertLessEqual(out[3].max().item(), 1.0 + 1e-6)
        self.assertGreaterEqual(out[4].min().item(), -1e-6)
        self.assertGreaterEqual(out[5].min().item(), -1e-6)
        self.assertLessEqual(out[5].max().item(), 1.0 + 1e-6)

    def test_matches_golden_reference(self) -> None:
        proj_ref_path = REFERENCE_DIR / "baseline_proj_sample0.pt"
        pred_ref_path = REFERENCE_DIR / "baseline_pred_sample0.pt"
        meta_path = REFERENCE_DIR / "baseline_meta.json"
        if not proj_ref_path.exists():
            self.skipTest(
                f"Golden reference not found at {proj_ref_path}. "
                "Generate via: python scripts/benchmark.py --generate-reference"
            )

        meta = json.loads(meta_path.read_text())
        root = TEST_DIR if meta["split"] == "test" else TRAIN_DIR
        sample = root / meta["sample_name"]
        ref_proj = torch.load(proj_ref_path, map_location="cpu", weights_only=True)
        ref_pred = torch.load(pred_ref_path, map_location="cpu", weights_only=True)
        model = load_checkpoint(DEFAULT_CHECKPOINT, device=self.device)

        with torch.no_grad():
            proj = build_lidar_projections(
                sample,
                device=self.device,
                transforms=self.transforms,
            )
            assert proj is not None
            pred = model(proj.unsqueeze(0)).squeeze(0).cpu()
            proj_cpu = proj.cpu()

        max_proj_diff = (proj_cpu - ref_proj).abs().max().item()
        max_pred_diff = (pred - ref_pred).abs().max().item()
        self.assertLess(max_proj_diff, 1e-5, f"projection max_abs_diff={max_proj_diff}")
        self.assertLess(max_pred_diff, 1e-5, f"prediction max_abs_diff={max_pred_diff}")


if __name__ == "__main__":
    unittest.main()
