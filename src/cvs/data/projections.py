"""LiDAR-to-camera projection pipeline.

The default ``baseline`` backend reproduces the unoptimized commit ``2b735d5``
implementation verbatim (fixing only its one-argument ``construct()`` call-site
typo) so that all subsequent Track 1 optimizations and custom CUDA kernels can
be benchmarked and verified for numerical equivalence against an identical ground
truth.
"""

from contextlib import contextmanager
import json
from pathlib import Path
import time
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from torchvision.io import decode_image

from cvs.config import CAMERA_NAMES, make_default_transforms


@contextmanager
def _stage(
    name: str,
    device: torch.device,
    timings: dict[str, float] | None,
    nvtx: bool,
):
    if nvtx and device.type == "cuda":
        torch.cuda.nvtx.range_push(name)
    t0 = None
    if timings is not None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
    try:
        yield
    finally:
        if timings is not None and t0 is not None:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timings[name] = timings.get(name, 0.0) + (time.perf_counter() - t0) * 1000.0
        if nvtx and device.type == "cuda":
            torch.cuda.nvtx.range_pop()


def _build_lidar_projections_baseline(
    sample_path: Path,
    device: torch.device,
    transforms: nn.Sequential,
    cache_dir: Path | None = None,
    timings: dict[str, float] | None = None,
    nvtx: bool = False,
) -> torch.Tensor | None:
    """Exact pre-optimization baseline from commit 2b735d5."""
    cache_sample_path = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_sample_path = cache_dir / sample_path.name
        cache_sample_path.mkdir(exist_ok=True)

    with _stage("load_npz", device, timings, nvtx):
        loaded = np.load(file=sample_path / "input" / "lidar.npz")
        intensity_np = loaded["intensity"]
        xyz_np = loaded["xyz"]

    with _stage("h2d_lidar", device, timings, nvtx):
        intensity: torch.Tensor = torch.tensor(intensity_np).to(device)
        xyz: torch.Tensor = torch.tensor(xyz_np)
        colors = torch.zeros_like(xyz).to(device)
        ones = torch.ones(size=(xyz.size(dim=0), 1))
        points: torch.Tensor = torch.cat([xyz, ones], dim=1).to(device)

    with _stage("load_meta", device, timings, nvtx):
        meta: dict = json.loads(sample_path.joinpath("meta.json").read_text())
        trg_cam: str = meta["target_camera"]

    def project_batch(ts: str, cams: list[str]):
        intr = [meta["intrinsics"][c] for c in cams]
        Ks = torch.tensor(
            [[[i["fx"], 0, i["cx"]], [0, i["fy"], i["cy"]], [0, 0, 1]] for i in intr],
            device=device,
        )
        c2ws = torch.tensor([meta["poses_c2w"][ts][c] for c in cams], device=device)

        T = torch.linalg.inv(c2ws)  # (B, 4, 4)
        P = Ks @ T[:, :3, :]  # (B, 3, 4)
        proj = torch.einsum("bij,nj->bni", P, points)  # (B, N, 3)

        z = proj[..., 2]
        return z, proj[..., 0] / z, proj[..., 1] / z

    def depth_maps(
        z: torch.Tensor,
        x: torch.Tensor,
        y: torch.Tensor,
        w: int,
        h: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        is_visible = (z > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        xi, yi, zi = x[is_visible].long(), y[is_visible].long(), z[is_visible]

        pointcloud_ids = torch.nonzero(is_visible).squeeze(1)
        img_indexes = yi * w + xi

        depth_map = torch.full(size=(h * w,), fill_value=torch.inf).to(device)
        depth_map.scatter_reduce_(0, img_indexes, zi, reduce="amin", include_self=True)

        sentinel = points.size(0)
        is_valid_pixel = depth_map != torch.inf
        cand_ids = torch.where(
            zi == depth_map[img_indexes],
            pointcloud_ids,
            torch.full_like(pointcloud_ids, sentinel),
        )

        point_ids_per_pixel = torch.full(
            size=(h * w,), fill_value=sentinel, dtype=torch.int64
        ).to(device)
        point_ids_per_pixel.scatter_reduce_(
            0, img_indexes, cand_ids, reduce="amin", include_self=True
        )

        used_point_ids = point_ids_per_pixel[is_valid_pixel]
        return depth_map, used_point_ids, is_valid_pixel

    def construct(
        cam: str,
        depth_map: torch.Tensor,
        used_point_ids: torch.Tensor,
        is_valid_pixel: torch.Tensor,
    ) -> torch.Tensor:
        w = meta["intrinsics"][cam]["width"]
        h = meta["intrinsics"][cam]["height"]

        reconstructed_img = torch.zeros(size=(h * w, 3)).to(device)
        reconstructed_img[is_valid_pixel] = colors[used_point_ids]
        reconstructed_img = reconstructed_img.view(h, w, 3).permute(2, 0, 1)

        depth_map[is_valid_pixel] = 1.0 / (depth_map[is_valid_pixel] + 1e-6)
        depth_map[~is_valid_pixel] = 0.0
        depth_map = depth_map.view(1, h, w)

        intensity_map = torch.zeros(size=(h * w,)).to(device)
        intensity_map[is_valid_pixel] = intensity[used_point_ids]
        intensity_map = intensity_map.view(1, h, w).float() / 255.0

        final_tensor = torch.cat(
            [
                reconstructed_img,
                is_valid_pixel.view(1, h, w).float(),
                depth_map,
                intensity_map,
            ],
            dim=0,
        )
        return transforms(final_tensor)

    precomp: dict[tuple[str, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    for ts in ("t0", "t1"):
        with _stage("project_batch", device, timings, nvtx):
            z, x, y = project_batch(ts, list(CAMERA_NAMES))

        for b, cam in enumerate(CAMERA_NAMES):
            intr = meta["intrinsics"][cam]
            with _stage("depth_maps", device, timings, nvtx):
                depth_map, used_point_ids, is_valid_pixel = depth_maps(
                    z[b], x[b], y[b], intr["width"], intr["height"]
                )
                precomp[(ts, cam)] = (depth_map, used_point_ids, is_valid_pixel)

            with _stage("decode_images", device, timings, nvtx):
                img_cpu = decode_image(
                    str(sample_path / "input" / ts / f"{cam}.jpg")
                )

            with _stage("color_assign", device, timings, nvtx):
                original_img = img_cpu.float().flatten(start_dim=1).to(device) / 255.0
                colors[used_point_ids] = original_img[:, is_valid_pixel].permute(1, 0)

    for ts in ("t0", "t1", "target"):
        cams = [trg_cam] if ts == "target" else list(CAMERA_NAMES)
        for cam in cams:
            if cache_sample_path is None and ts != "target":
                continue

            if ts == "target":
                with _stage("project_target", device, timings, nvtx):
                    z, x, y = project_batch(ts, cams)
                    b = cams.index(cam)
                    intr = meta["intrinsics"][cam]
                    depth_map, used_point_ids, is_valid_pixel = depth_maps(
                        z[b], x[b], y[b], intr["width"], intr["height"]
                    )
            else:
                depth_map, used_point_ids, is_valid_pixel = precomp[(ts, cam)]

            with _stage("construct_target", device, timings, nvtx):
                final_tensor = construct(cam, depth_map, used_point_ids, is_valid_pixel)

            if cache_sample_path is None:
                return final_tensor

            torch.save(final_tensor.to(device="cpu"), cache_sample_path / f"{cam}_{ts}.pt")

            trg_src = (
                sample_path / "target" / f"{cam}.jpg"
                if ts == "target"
                else sample_path / "input" / ts / f"{cam}.jpg"
            )
            trg = transforms(decode_image(str(trg_src)).float() / 255.0)
            torch.save(trg.to(device="cpu"), cache_sample_path / f"trg_{cam}_{ts}.pt")

    return None


ProjectionBackend = Callable[..., torch.Tensor | None]

PROJECTION_BACKENDS: dict[str, ProjectionBackend] = {
    "baseline": _build_lidar_projections_baseline,
}


def build_lidar_projections(
    sample_path: Path,
    device: torch.device,
    transforms: nn.Sequential | None = None,
    cache_dir: Path | None = None,
    backend: str = "baseline",
    timings: dict[str, float] | None = None,
    nvtx: bool = False,
) -> torch.Tensor | None:
    """Build 6-channel LiDAR projection tensor(s) for a dataset sample."""
    if backend not in PROJECTION_BACKENDS:
        raise ValueError(
            f"Unknown projection backend {backend!r}. "
            f"Available: {sorted(PROJECTION_BACKENDS)}"
        )
    transforms = transforms if transforms is not None else make_default_transforms()
    return PROJECTION_BACKENDS[backend](
        sample_path=Path(sample_path),
        device=device,
        transforms=transforms,
        cache_dir=cache_dir,
        timings=timings,
        nvtx=nvtx,
    )
