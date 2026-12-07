"""LiDAR-to-camera projection pipeline."""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision.io import decode_image

from cvs.config import CACHE_DIR, CAMERA_NAMES, make_default_transforms


def read_lidar(
    sample_path: Path,
    cache_dir: Path | None = CACHE_DIR,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Read raw LiDAR arrays on CPU.

    Returns ``(packed_n4, None)`` when ``Cached_images/<sample>/lidar.npy`` exists,
    or ``(xyz, intensity)`` when falling back to ``input/lidar.npz``.
    """
    if cache_dir is not None:
        cached_npy = cache_dir / sample_path.name / "lidar.npy"
        if cached_npy.exists():
            return np.load(cached_npy, mmap_mode="c", allow_pickle=False), None

    with np.load(sample_path / "input" / "lidar.npz", allow_pickle=False) as data:
        return data["xyz"], data["intensity"]


def lidar_to_device(
    arr_a: np.ndarray,
    arr_b: np.ndarray | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Transfer LiDAR arrays to ``device`` and allocate GPU ``points`` & ``colors``."""
    if arr_b is None:
        lidar_gpu = torch.from_numpy(arr_a).to(device)
        intensity = lidar_gpu[:, 3].clone()
        points = lidar_gpu
        points[:, 3] = 1.0
    else:
        xyz = torch.from_numpy(arr_a).to(device, non_blocking=True)
        intensity = torch.from_numpy(arr_b).to(device, non_blocking=True)
        points = torch.empty((xyz.size(0), 4), dtype=xyz.dtype, device=device)
        points[:, :3] = xyz
        points[:, 3] = 1.0

    colors = torch.zeros((points.size(0), 3), dtype=points.dtype, device=device)
    return points, intensity, colors


def load_meta(sample_path: Path) -> dict:
    return json.loads((sample_path / "meta.json").read_text())


def project_batch(
    points: torch.Tensor,
    meta: dict,
    ts: str,
    cams: list[str],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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


def build_depth_map(
    z: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    w: int,
    h: int,
    n_points: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    is_visible = (z > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    xi, yi, zi = x[is_visible].long(), y[is_visible].long(), z[is_visible]

    pointcloud_ids = torch.nonzero(is_visible).squeeze(1)
    img_indexes = yi * w + xi

    depth_map = torch.full(size=(h * w,), fill_value=torch.inf).to(device)
    depth_map.scatter_reduce_(0, img_indexes, zi, reduce="amin", include_self=True)

    is_valid_pixel = depth_map != torch.inf
    cand_ids = torch.where(
        zi == depth_map[img_indexes],
        pointcloud_ids,
        torch.full_like(pointcloud_ids, n_points),
    )

    point_ids_per_pixel = torch.full(
        size=(h * w,), fill_value=n_points, dtype=torch.int64
    ).to(device)
    point_ids_per_pixel.scatter_reduce_(
        0, img_indexes, cand_ids, reduce="amin", include_self=True
    )

    used_point_ids = point_ids_per_pixel[is_valid_pixel]
    return depth_map, used_point_ids, is_valid_pixel


def decode_camera_image(img_path: Path) -> torch.Tensor:
    return decode_image(str(img_path))


def assign_colors(
    colors: torch.Tensor,
    img_cpu: torch.Tensor,
    used_point_ids: torch.Tensor,
    is_valid_pixel: torch.Tensor,
    device: torch.device,
) -> None:
    original_img = img_cpu.float().flatten(start_dim=1).to(device) / 255.0
    colors[used_point_ids] = original_img[:, is_valid_pixel].permute(1, 0)


def construct_view(
    cam: str,
    meta: dict,
    colors: torch.Tensor,
    intensity: torch.Tensor,
    depth_map: torch.Tensor,
    used_point_ids: torch.Tensor,
    is_valid_pixel: torch.Tensor,
    transforms: nn.Sequential,
    device: torch.device,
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


def build_lidar_projections(
    sample_path: Path,
    device: torch.device,
    transforms: nn.Sequential | None = None,
    cache_dir: Path | None = None,
) -> torch.Tensor | None:
    """Build 6-channel LiDAR projection tensor(s) for a dataset sample."""
    sample_path = Path(sample_path)
    transforms = transforms if transforms is not None else make_default_transforms()

    cache_sample_path = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_sample_path = cache_dir / sample_path.name
        cache_sample_path.mkdir(exist_ok=True)

    with torch.cuda.nvtx.range("load_lidar"):
        arr_a, arr_b = read_lidar(sample_path)
    with torch.cuda.nvtx.range("h2d_lidar"):
        points, intensity, colors = lidar_to_device(arr_a, arr_b, device)
    n_points = points.size(0)

    with torch.cuda.nvtx.range("load_meta"):
        meta = load_meta(sample_path)
    trg_cam: str = meta["target_camera"]

    precomp: dict[tuple[str, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    for ts in ("t0", "t1"):
        with torch.cuda.nvtx.range(f"project_batch_{ts}"):
            z, x, y = project_batch(points, meta, ts, list(CAMERA_NAMES), device)
        for b, cam in enumerate(CAMERA_NAMES):
            intr = meta["intrinsics"][cam]
            with torch.cuda.nvtx.range(f"depth_map_{ts}_{cam}"):
                depth_map, used_point_ids, is_valid_pixel = build_depth_map(
                    z[b], x[b], y[b], intr["width"], intr["height"], n_points, device
                )
                precomp[(ts, cam)] = (depth_map, used_point_ids, is_valid_pixel)

            with torch.cuda.nvtx.range(f"decode_{ts}_{cam}"):
                img_cpu = decode_camera_image(sample_path / "input" / ts / f"{cam}.jpg")

            with torch.cuda.nvtx.range(f"assign_colors_{ts}_{cam}"):
                assign_colors(colors, img_cpu, used_point_ids, is_valid_pixel, device)

    for ts in ("t0", "t1", "target"):
        cams = [trg_cam] if ts == "target" else list(CAMERA_NAMES)
        for cam in cams:
            if cache_sample_path is None and ts != "target":
                continue

            if ts == "target":
                with torch.cuda.nvtx.range("project_target"):
                    z, x, y = project_batch(points, meta, ts, cams, device)
                    b = cams.index(cam)
                    intr = meta["intrinsics"][cam]
                    depth_map, used_point_ids, is_valid_pixel = build_depth_map(
                        z[b], x[b], y[b], intr["width"], intr["height"], n_points, device
                    )
            else:
                depth_map, used_point_ids, is_valid_pixel = precomp[(ts, cam)]

            with torch.cuda.nvtx.range(f"construct_{ts}_{cam}"):
                final_tensor = construct_view(
                    cam,
                    meta,
                    colors,
                    intensity,
                    depth_map,
                    used_point_ids,
                    is_valid_pixel,
                    transforms,
                    device,
                )

            if cache_sample_path is None:
                return final_tensor

            torch.save(final_tensor.cpu(), cache_sample_path / f"{cam}_{ts}.pt")

            trg_src = (
                sample_path / "target" / f"{cam}.jpg"
                if ts == "target"
                else sample_path / "input" / ts / f"{cam}.jpg"
            )
            trg = transforms(decode_camera_image(trg_src).float() / 255.0)
            torch.save(trg.cpu(), cache_sample_path / f"trg_{cam}_{ts}.pt")

    return None
