"""LiDAR-to-camera projection pipeline."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchcodec.decoders import decode_image

from cvs.config import CACHE_DIR, CAMERA_NAMES, make_default_transforms


def read_lidar(
    sample_path: Path,
    cache_dir: Path | None = CACHE_DIR,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Read raw LiDAR arrays on CPU.

    Returns ``(xyz, intensity, is_soa)`` where ``xyz`` is ``(3, N)`` float32
    and ``intensity`` is ``(N,)`` uint8 when cached under ``Cached_images/<sample>/``,
    or ``(N, 3)`` / ``(N,)`` float32 when falling back to ``input/lidar.npz``.
    """
    if cache_dir is not None:
        sample_cache = cache_dir / sample_path.name
        xyz_path = sample_cache / "xyz_soa.npy"
        inten_path = sample_cache / "intensity.npy"
        if xyz_path.exists() and inten_path.exists():
            return (
                np.load(xyz_path, mmap_mode="c", allow_pickle=False),
                np.load(inten_path, mmap_mode="c", allow_pickle=False),
                True,
            )

    with np.load(sample_path / "input" / "lidar.npz", allow_pickle=False) as data:
        return data["xyz"], data["intensity"], False


def lidar_to_device(
    xyz_np: np.ndarray,
    intensity_np: np.ndarray,
    is_soa: bool,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Transfer LiDAR arrays to ``device`` and allocate ``colors``."""
    if is_soa:
        xyz_T = torch.from_numpy(xyz_np).to(device)
        intensity = torch.from_numpy(intensity_np).to(device)
    else:
        xyz_T = torch.from_numpy(xyz_np).to(device, non_blocking=True).T.contiguous()
        intensity = torch.from_numpy(intensity_np).to(device, non_blocking=True)

    colors = torch.zeros((xyz_T.size(1), 3), dtype=torch.uint8, device=device)
    return xyz_T, intensity, colors


def load_meta(sample_path: Path) -> dict:
    return json.loads((sample_path / "meta.json").read_text())


def compute_projection_matrices(
    meta: dict,
    ts: str,
    cams: list[str],
    device: torch.device,
) -> torch.Tensor:
    intr = [meta["intrinsics"][c] for c in cams]
    Ks = torch.tensor(
        [[[i["fx"], 0, i["cx"]], [0, i["fy"], i["cy"]], [0, 0, 1]] for i in intr],
        device=device,
    )
    c2ws = torch.tensor([meta["poses_c2w"][ts][c] for c in cams], device=device)
    T = torch.linalg.inv(c2ws)  # (B, 4, 4)
    return Ks @ T[:, :3, :]  # (B, 3, 4)


def project_batch(
    xyz_T: torch.Tensor,
    meta: dict,
    ts: str,
    cams: list[str],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    P = compute_projection_matrices(meta, ts, cams, device)  # (B, 3, 4)
    B = P.size(0)
    R = P[:, :, :3].reshape(B * 3, 3)
    t = P[:, :, 3].reshape(B * 3, 1)
    proj = torch.addmm(t, R, xyz_T).view(B, 3, -1)  # (B, 3, N) unit-stride rows
    z = proj[:, 2, :]
    x = proj[:, 0, :].div_(z)
    y = proj[:, 1, :].div_(z)
    return z, x, y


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
    pointcloud_ids = torch.nonzero(is_visible).squeeze(1)

    xi = x[pointcloud_ids].long()
    yi = y[pointcloud_ids].long()
    zi = z[pointcloud_ids]
    img_indexes = yi * w + xi

    depth_map = torch.full((h * w,), torch.inf, device=device)
    depth_map.scatter_reduce_(0, img_indexes, zi, reduce="amin", include_self=True)

    valid_pixels = torch.nonzero(depth_map != torch.inf).squeeze(1)
    cand_ids = torch.where(
        zi == depth_map[img_indexes],
        pointcloud_ids.to(torch.int32),
        n_points,
    )

    point_ids_per_pixel = torch.full((h * w,), n_points, dtype=torch.int32, device=device)
    point_ids_per_pixel.scatter_reduce_(
        0, img_indexes, cand_ids, reduce="amin", include_self=True
    )

    used_point_ids = point_ids_per_pixel[valid_pixels]
    return depth_map, used_point_ids, valid_pixels


def decode_camera_image(img_path: Path) -> torch.Tensor:
    return decode_image(img_path, mode="RGB")


def assign_colors(
    colors: torch.Tensor,
    img_cpu: torch.Tensor,
    used_point_ids: torch.Tensor,
    valid_pixels: torch.Tensor,
    device: torch.device,
) -> None:
    img_gpu = img_cpu.to(device, non_blocking=True).flatten(start_dim=1)
    colors[used_point_ids] = img_gpu[:, valid_pixels].permute(1, 0)


def construct_view(
    cam: str,
    meta: dict,
    colors: torch.Tensor,
    intensity: torch.Tensor,
    depth_map: torch.Tensor,
    used_point_ids: torch.Tensor,
    valid_pixels: torch.Tensor,
    transforms: nn.Sequential,
    device: torch.device,
) -> torch.Tensor:
    w = meta["intrinsics"][cam]["width"]
    h = meta["intrinsics"][cam]["height"]

    reconstructed_img = torch.zeros((h * w, 3), device=device)
    reconstructed_img[valid_pixels] = colors[used_point_ids].float().div_(255.0)
    reconstructed_img = reconstructed_img.view(h, w, 3).permute(2, 0, 1)

    mask = torch.zeros((h * w,), device=device)
    mask[valid_pixels] = 1.0
    mask = mask.view(1, h, w)

    inv_depth = torch.zeros((h * w,), device=device)
    inv_depth[valid_pixels] = 1.0 / (depth_map[valid_pixels] + 1e-6)
    inv_depth = inv_depth.view(1, h, w)

    intensity_map = torch.zeros((h * w,), device=device)
    intensity_map[valid_pixels] = intensity[used_point_ids].float().div_(255.0)
    intensity_map = intensity_map.view(1, h, w)

    final_tensor = torch.cat(
        [reconstructed_img, mask, inv_depth, intensity_map],
        dim=0,
    )
    return transforms(final_tensor)


def build_lidar_projections(
    sample_path: Path,
    device: torch.device,
    transforms: nn.Sequential | None = None,
    cache_dir: Path | None = None,
    executor: ThreadPoolExecutor | None = None,
) -> torch.Tensor | None:
    """Build 6-channel LiDAR projection tensor(s) for a dataset sample."""
    sample_path = Path(sample_path)
    transforms = transforms if transforms is not None else make_default_transforms()

    cache_sample_path = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_sample_path = cache_dir / sample_path.name
        cache_sample_path.mkdir(exist_ok=True)

    precomp: dict[tuple[str, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    owns_pool = executor is None
    pool = ThreadPoolExecutor(max_workers=6) if owns_pool else executor
    try:
        img_futures = {
            (ts, cam): pool.submit(
                decode_camera_image, sample_path / "input" / ts / f"{cam}.jpg"
            )
            for ts in ("t0", "t1")
            for cam in CAMERA_NAMES
        }

        with torch.cuda.nvtx.range("load_lidar"):
            xyz_np, intensity_np, is_soa = read_lidar(sample_path)
        with torch.cuda.nvtx.range("h2d_lidar"):
            xyz_T, intensity, colors = lidar_to_device(xyz_np, intensity_np, is_soa, device)
        n_points = xyz_T.size(1)

        with torch.cuda.nvtx.range("load_meta"):
            meta = load_meta(sample_path)
        trg_cam: str = meta["target_camera"]

        for ts in ("t0", "t1"):
            with torch.cuda.nvtx.range(f"project_batch_{ts}"):
                z, x, y = project_batch(xyz_T, meta, ts, list(CAMERA_NAMES), device)
            for b, cam in enumerate(CAMERA_NAMES):
                intr = meta["intrinsics"][cam]
                with torch.cuda.nvtx.range(f"depth_map_{ts}_{cam}"):
                    depth_map, used_point_ids, valid_pixels = build_depth_map(
                        z[b], x[b], y[b], intr["width"], intr["height"], n_points, device
                    )
                    if cache_sample_path is not None:
                        precomp[(ts, cam)] = (depth_map, used_point_ids, valid_pixels)

                with torch.cuda.nvtx.range(f"decode_{ts}_{cam}"):
                    img_cpu = img_futures[(ts, cam)].result()

                with torch.cuda.nvtx.range(f"assign_colors_{ts}_{cam}"):
                    assign_colors(colors, img_cpu, used_point_ids, valid_pixels, device)
            del z, x, y
    finally:
        if owns_pool:
            pool.shutdown(wait=True)

    for ts in ("t0", "t1", "target"):
        cams = [trg_cam] if ts == "target" else list(CAMERA_NAMES)
        for cam in cams:
            if cache_sample_path is None and ts != "target":
                continue

            if ts == "target":
                with torch.cuda.nvtx.range("project_target"):
                    z, x, y = project_batch(xyz_T, meta, ts, cams, device)
                    intr = meta["intrinsics"][cam]
                    depth_map, used_point_ids, valid_pixels = build_depth_map(
                        z[0], x[0], y[0], intr["width"], intr["height"], n_points, device
                    )
                    del z, x, y
            else:
                depth_map, used_point_ids, valid_pixels = precomp[(ts, cam)]

            with torch.cuda.nvtx.range(f"construct_{ts}_{cam}"):
                final_tensor = construct_view(
                    cam,
                    meta,
                    colors,
                    intensity,
                    depth_map,
                    used_point_ids,
                    valid_pixels,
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
