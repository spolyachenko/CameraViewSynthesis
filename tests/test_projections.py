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
        out = build_lidar_projections(self.sample0, device=self.device, transforms=self.transforms)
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
            self.skipTest(f"Golden reference not found at {proj_ref_path}. Run benchmark.py --generate-reference")

        meta = json.loads(meta_path.read_text())
        root = TEST_DIR if meta["split"] == "test" else TRAIN_DIR
        sample = root / meta["sample_name"]
        ref_proj = torch.load(proj_ref_path, map_location="cpu", weights_only=True)
        ref_pred = torch.load(pred_ref_path, map_location="cpu", weights_only=True)
        model = load_checkpoint(DEFAULT_CHECKPOINT, device=self.device)

        with torch.inference_mode():
            proj = build_lidar_projections(sample, device=self.device, transforms=self.transforms)
            assert proj is not None
            pred = model(proj.unsqueeze(0)).squeeze(0).cpu()
            proj_cpu = proj.cpu()

        proj_diff = (proj_cpu - ref_proj).abs()
        pred_diff = (pred - ref_pred).abs()

        # Baseline ref used fp32 P@[p,1] (~0.8% raw pixel fp32 cancellation vs fp64 truth)
        self.assertLess(proj_diff.mean().item(), 0.005)
        self.assertLess(pred_diff.mean().item(), 0.003)
        self.assertLess(pred_diff.max().item(), 0.04)

    def test_cuda_matches_fp64_geometry(self) -> None:
        from cvs.data.projections import lidar_to_device, load_meta, prepare_camera_spec, read_lidar
        from cvs.kernels import get_lidar_proj_ext

        xyz_np, inten_np, layout, _origin = read_lidar(self.sample0)
        xyz_T, _, _ = lidar_to_device(xyz_np, inten_np, layout, self.device)
        meta = load_meta(self.sample0)
        P_all, widths, heights, offsets, views, total_pixels = prepare_camera_spec(meta, self.device)
        ts, cam, w, h, off = views[12]

        ext = get_lidar_proj_ext()
        zbuf = ext.project_zbuffers(xyz_T, P_all, widths, heights, offsets, total_pixels)
        cuda_valid = zbuf[off : off + w * h] != -1

        intr = meta["intrinsics"][cam]
        K64 = torch.tensor(
            [[intr["fx"], 0.0, intr["cx"]], [0.0, intr["fy"], intr["cy"]], [0.0, 0.0, 1.0]],
            dtype=torch.float64,
            device=self.device,
        )
        c2w64 = torch.tensor(meta["poses_c2w"][ts][cam], dtype=torch.float64, device=self.device)
        P64 = K64 @ torch.linalg.inv(c2w64)[:3, :]
        ones64 = torch.ones((xyz_T.size(1), 1), dtype=torch.float64, device=self.device)
        pts64 = torch.cat([xyz_T.T.double(), ones64], dim=1)
        proj64 = pts64 @ P64.T
        z64 = proj64[:, 2]
        x64 = proj64[:, 0] / z64
        y64 = proj64[:, 1] / z64
        vis64 = (z64 > 0) & (x64 >= 0) & (x64 < w) & (y64 >= 0) & (y64 < h)

        dm64 = torch.full((h * w,), torch.inf, dtype=torch.float64, device=self.device)
        pix64 = y64[vis64].long() * w + x64[vis64].long()
        dm64.scatter_reduce_(0, pix64, z64[vis64], reduce="amin", include_self=True)
        valid64 = dm64 != torch.inf

        mask_match = (cuda_valid == valid64).float().mean().item()
        self.assertGreater(mask_match, 0.9995, f"fp64 raw mask match was only {mask_match * 100:.4f}%")

    def test_fp16_preproc_invariants(self) -> None:
        out_f16 = build_lidar_projections(self.sample0, device=self.device, transforms=self.transforms, fp16=True)
        assert out_f16 is not None
        self.assertEqual(tuple(out_f16.shape), (6, 512, 512))
        self.assertEqual(out_f16.dtype, torch.float16)
        self.assertTrue(torch.isfinite(out_f16).all())


if __name__ == "__main__":
    unittest.main()
