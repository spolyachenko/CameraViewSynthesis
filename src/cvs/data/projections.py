"""LiDAR-to-camera projection pipeline (pipelined fused CUDA extension backend)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision.io import ImageReadMode, decode_image

from cvs.config import CACHE_DIR, CAMERA_NAMES, make_default_transforms
from cvs.kernels import get_lidar_proj_ext

CameraView = tuple[str, str, int, int, int]
CameraSpec = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[CameraView], int]

_MADV_WILLNEED = 3
try:
    _LIBC = ctypes.CDLL("libc.so.6")
except OSError:
    _LIBC = None


def _advise_willneed(arr: np.ndarray) -> None:
    """Hint kernel to asynchronously prefetch memory-mapped pages."""
    if _LIBC is None or arr.nbytes == 0:
        return
    ptr = arr.ctypes.data
    aligned = ptr & ~4095
    length = arr.nbytes + (ptr - aligned)
    _LIBC.madvise(ctypes.c_void_p(aligned), ctypes.c_size_t(length), ctypes.c_int(_MADV_WILLNEED))


class ProjectionWorkspace:
    """Caller-owned reusable pinned host buffers, CUDA copy stream, and decode thread pool."""

    def __init__(
        self,
        device: torch.device,
        chunk_size: int = 1_000_000,
        f16_chunk_size: int = 2_000_000,
        max_workers: int = 4,
        max_img_bytes: int = 24 * 1024 * 1024,
        max_points_hint: int = 14_000_000,
    ) -> None:
        self.device = device
        self.chunk_size = chunk_size
        self.f16_chunk_size = f16_chunk_size
        self.pool = ThreadPoolExecutor(max_workers=max_workers)
        self.copy_stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None

        if device.type == "cuda":
            with torch.inference_mode(False):
                self.pinned_xyz = [
                    torch.empty((3, chunk_size), dtype=torch.float32, pin_memory=True) for _ in range(2)
                ]
                self.pinned_xyz_np = [t.numpy() for t in self.pinned_xyz]
                self.pinned_xyz_f16 = [
                    torch.empty(3 * f16_chunk_size, dtype=torch.float16, pin_memory=True) for _ in range(2)
                ]
                self.pinned_xyz_f16_np = [t.numpy() for t in self.pinned_xyz_f16]
                self._pinned_imgs = torch.empty(max_img_bytes, dtype=torch.uint8, pin_memory=True)
                self._pinned_intensity = torch.empty(max_points_hint, dtype=torch.uint8, pin_memory=True)
                self.pinned_P = torch.empty((16, 3, 4), dtype=torch.float32, pin_memory=True)
                self.pinned_wh_off = torch.empty((3, 16), dtype=torch.int32, pin_memory=True)
            self.h2d_ev = [torch.cuda.Event() for _ in range(2)]
            self.proj_ev = [torch.cuda.Event() for _ in range(2)]
            self.imgs_wave_ev = [torch.cuda.Event() for _ in range(3)]
            self.inten_ev = torch.cuda.Event()
        else:
            self.pinned_xyz = []
            self.pinned_xyz_np = []
            self.pinned_xyz_f16 = []
            self.pinned_xyz_f16_np = []
            self._pinned_imgs = None
            self._pinned_intensity = None
            self.pinned_P = None
            self.pinned_wh_off = None
            self.h2d_ev = []
            self.proj_ev = []
            self.imgs_wave_ev = []
            self.inten_ev = None

    def ensure_pinned_imgs(self, n_bytes: int) -> torch.Tensor:
        if self._pinned_imgs is None or self._pinned_imgs.numel() < n_bytes:
            with torch.inference_mode(False):
                self._pinned_imgs = torch.empty(n_bytes, dtype=torch.uint8, pin_memory=True)
        return self._pinned_imgs[:n_bytes]

    def ensure_pinned_intensity(self, n_points: int) -> torch.Tensor:
        if self._pinned_intensity is None or self._pinned_intensity.numel() < n_points:
            with torch.inference_mode(False):
                self._pinned_intensity = torch.empty(n_points, dtype=torch.uint8, pin_memory=True)
        return self._pinned_intensity[:n_points]

    def close(self) -> None:
        self.pool.shutdown(wait=True)

    def __enter__(self) -> "ProjectionWorkspace":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def read_lidar(
    sample_path: Path,
    cache_dir: Path | None = CACHE_DIR,
    prefer_fp16: bool = False,
) -> tuple[np.ndarray, np.ndarray, str, np.ndarray | None]:
    """Read raw LiDAR arrays on CPU.

    Returns ``(xyz, intensity, layout, origin)`` where ``layout`` is one of:
    - ``"f16_chunks"``: flat chunked-contiguous ``(3 * N,)`` float16 relative to ``origin`` (float64[3])
    - ``"soa_f32"``: ``(3, N)`` float32 + ``(N,)`` uint8
    - ``"npz_aos"``: fallback ``(N, 3)`` float32 + ``(N,)`` float32 from ``lidar.npz``
    """
    if cache_dir is not None:
        sample_cache = cache_dir / sample_path.name
        inten_path = sample_cache / "intensity.npy"
        if prefer_fp16:
            f16_path = sample_cache / "xyz_f16_chunks.npy"
            orig_path = sample_cache / "xyz_f16_origin.npy"
            if f16_path.exists() and orig_path.exists() and inten_path.exists():
                xyz_f16 = np.load(f16_path, mmap_mode="r", allow_pickle=False)
                inten = np.load(inten_path, mmap_mode="r", allow_pickle=False)
                origin = np.load(orig_path, allow_pickle=False)
                _advise_willneed(xyz_f16)
                _advise_willneed(inten)
                return xyz_f16, inten, "f16_chunks", origin

        xyz_path = sample_cache / "xyz_soa.npy"
        if xyz_path.exists() and inten_path.exists():
            xyz = np.load(xyz_path, mmap_mode="r", allow_pickle=False)
            inten = np.load(inten_path, mmap_mode="r", allow_pickle=False)
            _advise_willneed(xyz)
            _advise_willneed(inten)
            return xyz, inten, "soa_f32", None

    with np.load(sample_path / "input" / "lidar.npz", allow_pickle=False) as data:
        return data["xyz"], data["intensity"], "npz_aos", None


def lidar_to_device(
    xyz_np: np.ndarray,
    intensity_np: np.ndarray,
    layout: str | bool,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-shot transfer of LiDAR arrays to ``device`` (used outside chunked pipeline)."""
    xyz_w = xyz_np if xyz_np.flags.writeable else xyz_np.copy()
    inten_w = intensity_np if intensity_np.flags.writeable else intensity_np.copy()
    is_soa = layout is True or layout == "soa_f32"
    if is_soa:
        xyz_T = torch.from_numpy(xyz_w).to(device)
        intensity = torch.from_numpy(inten_w).to(device)
    else:
        xyz_T = torch.from_numpy(xyz_w).to(device, non_blocking=True).T.contiguous()
        intensity = torch.from_numpy(inten_w).to(device=device, dtype=torch.uint8, non_blocking=True)

    colors = torch.zeros(xyz_T.size(1), dtype=torch.int32, device=device)
    return xyz_T, intensity, colors


def load_meta(sample_path: Path) -> dict:
    return json.loads((sample_path / "meta.json").read_text())


def prepare_camera_spec(
    meta: dict,
    device: torch.device,
    origin: np.ndarray | None = None,
    workspace: ProjectionWorkspace | None = None,
) -> CameraSpec:
    """Compute cancellation-free projection matrices on CPU and pack layout for all 13 views."""
    trg_cam: str = meta["target_camera"]
    view_list = [("t0", c) for c in CAMERA_NAMES] + [("t1", c) for c in CAMERA_NAMES] + [("target", trg_cam)]

    n_views = len(view_list)
    Ks = np.zeros((n_views, 3, 3), dtype=np.float64)
    c2ws = np.empty((n_views, 4, 4), dtype=np.float64)
    widths_np = np.empty(n_views, dtype=np.int32)
    heights_np = np.empty(n_views, dtype=np.int32)
    offsets_np = np.empty(n_views, dtype=np.int32)
    views: list[CameraView] = []
    offset = 0

    for idx, (ts, cam) in enumerate(view_list):
        intr = meta["intrinsics"][cam]
        w, h = int(intr["width"]), int(intr["height"])
        Ks[idx, 0, 0] = intr["fx"]
        Ks[idx, 0, 2] = intr["cx"]
        Ks[idx, 1, 1] = intr["fy"]
        Ks[idx, 1, 2] = intr["cy"]
        Ks[idx, 2, 2] = 1.0
        c2ws[idx] = meta["poses_c2w"][ts][cam]
        widths_np[idx] = w
        heights_np[idx] = h
        offsets_np[idx] = offset
        views.append((ts, cam, w, h, offset))
        offset += w * h

    # Cancellation-free form: KR @ (p_rel - (cam_pos - origin)), computed in fp64 before casting to fp32
    KR = np.matmul(Ks, np.swapaxes(c2ws[:, :3, :3], 1, 2)).reshape(n_views, 9)
    cam_pos = c2ws[:, :3, 3] if origin is None else (c2ws[:, :3, 3] - origin[None, :])
    P_np = np.ascontiguousarray(np.concatenate([KR, cam_pos], axis=1).reshape(n_views, 3, 4), dtype=np.float32)
    wh_np = np.stack([widths_np, heights_np, offsets_np], axis=0)

    if workspace is not None and workspace.pinned_P is not None and workspace.pinned_wh_off is not None:
        np.copyto(workspace.pinned_P[:n_views].numpy(), P_np)
        np.copyto(workspace.pinned_wh_off[:, :n_views].numpy(), wh_np)
        P_all = workspace.pinned_P[:n_views].to(device, non_blocking=True)
        wh_off = workspace.pinned_wh_off[:, :n_views].to(device, non_blocking=True)
    else:
        P_all = torch.from_numpy(P_np).to(device, non_blocking=True)
        wh_off = torch.from_numpy(wh_np).to(device, non_blocking=True)
    return P_all, wh_off[0], wh_off[1], wh_off[2], views, offset


def decode_camera_image(img_path: Path) -> torch.Tensor:
    return decode_image(str(img_path), mode=ImageReadMode.RGB)


def _decode_into_pinned(img_path: Path, dst_np: np.ndarray) -> None:
    img = decode_image(str(img_path), mode=ImageReadMode.RGB)
    np.copyto(dst_np, img.numpy().reshape(-1))


def build_lidar_projections(
    sample_path: Path,
    device: torch.device,
    transforms: nn.Sequential | None = None,
    cache_dir: Path | None = None,
    workspace: ProjectionWorkspace | None = None,
    fp16: bool = False,
) -> torch.Tensor | None:
    """Build 6-channel LiDAR projection tensor(s) using pipelined fused CUDA kernels."""
    sample_path = Path(sample_path)
    transforms = transforms if transforms is not None else make_default_transforms()
    ext = get_lidar_proj_ext()

    cache_sample_path = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_sample_path = cache_dir / sample_path.name
        cache_sample_path.mkdir(exist_ok=True)

    owns_ws = workspace is None
    ws = ProjectionWorkspace(device) if owns_ws else workspace
    try:
        with torch.cuda.nvtx.range("load_meta"):
            meta = load_meta(sample_path)

        trg_cam: str = meta["target_camera"]
        view_list = [("t0", c) for c in CAMERA_NAMES] + [("t1", c) for c in CAMERA_NAMES] + [("target", trg_cam)]
        zbuf_offsets_12: list[int] = []
        img_byte_offsets: list[int] = []
        img_pixels: list[int] = []
        total_img_bytes = 0
        cam_off = 0
        for idx, (_ts, cam) in enumerate(view_list):
            intr = meta["intrinsics"][cam]
            npix = int(intr["width"]) * int(intr["height"])
            if idx < 12:
                zbuf_offsets_12.append(cam_off)
                img_byte_offsets.append(total_img_bytes)
                img_pixels.append(npix)
                total_img_bytes += 3 * npix
            cam_off += npix
        with torch.cuda.nvtx.range("load_lidar"):
            xyz_np, intensity_np, layout, origin = read_lidar(sample_path, prefer_fp16=fp16)

        pinned_imgs = ws.ensure_pinned_imgs(total_img_bytes)
        pinned_imgs_np = pinned_imgs.numpy()

        # Submit 12 JPEG decodes (3 exact waves on 4 workers) after LiDAR mmap setup
        img_futures = [
            ws.pool.submit(
                _decode_into_pinned,
                sample_path / "input" / ts / f"{cam}.jpg",
                pinned_imgs_np[img_byte_offsets[i] : img_byte_offsets[i] + 3 * img_pixels[i]],
            )
            for i, (ts, cam) in enumerate(view_list[:12])
        ]

        if layout == "f16_chunks":
            n_points = int(xyz_np.size // 3)
        elif layout == "soa_f32":
            n_points = int(xyz_np.shape[1])
        else:
            n_points = int(xyz_np.shape[0])

        with torch.cuda.nvtx.range("prepare_cameras"):
            P_all, widths, heights, offsets, views, total_pixels = prepare_camera_spec(
                meta, device, origin=origin, workspace=ws
            )

        zbuf = torch.empty(total_pixels, dtype=torch.int64, device=device)
        ext.reset_zbuf(zbuf)
        colors = torch.zeros(n_points, dtype=torch.int32, device=device)

        compute_stream = torch.cuda.current_stream(device)
        copy_stream = ws.copy_stream
        assert copy_stream is not None
        assert len(ws.imgs_wave_ev) == 3 and ws.inten_ev is not None

        if layout == "f16_chunks":
            chunk_size = ws.f16_chunk_size
            gpu_xyz = [torch.empty(3 * chunk_size, dtype=torch.float16, device=device) for _ in range(2)]
            with torch.cuda.nvtx.range("stream_project_zbuf"):
                for k, start in enumerate(range(0, n_points, chunk_size)):
                    slot = k & 1
                    c_len = min(chunk_size, n_points - start)
                    elems = 3 * c_len
                    if k >= 2:
                        ws.h2d_ev[slot].synchronize()
                    np.copyto(ws.pinned_xyz_f16_np[slot][:elems], xyz_np[3 * start : 3 * start + elems])
                    with torch.cuda.stream(copy_stream):
                        if k >= 2:
                            copy_stream.wait_event(ws.proj_ev[slot])
                        gpu_xyz[slot].record_stream(copy_stream)
                        gpu_xyz[slot][:elems].copy_(ws.pinned_xyz_f16[slot][:elems], non_blocking=True)
                        ws.h2d_ev[slot].record(copy_stream)
                    compute_stream.wait_event(ws.h2d_ev[slot])
                    ext.project_zbuffers_into(
                        gpu_xyz[slot][:elems].view(3, c_len), P_all, widths, heights, offsets, zbuf, start
                    )
                    ws.proj_ev[slot].record(compute_stream)
            del gpu_xyz
        elif layout == "soa_f32":
            chunk_size = ws.chunk_size
            gpu_xyz_f32 = [torch.empty((3, chunk_size), dtype=torch.float32, device=device) for _ in range(2)]
            with torch.cuda.nvtx.range("stream_project_zbuf"):
                for k, start in enumerate(range(0, n_points, chunk_size)):
                    slot = k & 1
                    c_len = min(chunk_size, n_points - start)
                    if k >= 2:
                        ws.h2d_ev[slot].synchronize()
                    np.copyto(ws.pinned_xyz_np[slot][:, :c_len], xyz_np[:, start : start + c_len])
                    with torch.cuda.stream(copy_stream):
                        if k >= 2:
                            copy_stream.wait_event(ws.proj_ev[slot])
                        gpu_xyz_f32[slot].record_stream(copy_stream)
                        if c_len == chunk_size:
                            gpu_xyz_f32[slot].copy_(ws.pinned_xyz[slot], non_blocking=True)
                        else:
                            gpu_xyz_f32[slot][:, :c_len].copy_(ws.pinned_xyz[slot][:, :c_len], non_blocking=True)
                        ws.h2d_ev[slot].record(copy_stream)
                    compute_stream.wait_event(ws.h2d_ev[slot])
                    ext.project_zbuffers_into(
                        gpu_xyz_f32[slot][:, :c_len], P_all, widths, heights, offsets, zbuf, start
                    )
                    ws.proj_ev[slot].record(compute_stream)
            del gpu_xyz_f32
        else:
            xyz_T = torch.from_numpy(xyz_np).to(device, non_blocking=True).T.contiguous()
            intensity = torch.from_numpy(intensity_np).to(device=device, dtype=torch.uint8, non_blocking=True)
            ext.project_zbuffers_into(xyz_T, P_all, widths, heights, offsets, zbuf, 0)
            del xyz_T

        # Pipeline 12 cameras in 3 waves of 4 (matching the 4-worker decode pool), then overlap intensity copy
        gpu_imgs = torch.empty(total_img_bytes, dtype=torch.uint8, device=device)
        for wave_idx, w_start in enumerate((0, 4, 8)):
            for fut in img_futures[w_start : w_start + 4]:
                fut.result()
            b0 = img_byte_offsets[w_start]
            b1 = img_byte_offsets[w_start + 3] + 3 * img_pixels[w_start + 3]
            with torch.cuda.stream(copy_stream):
                if wave_idx == 0:
                    gpu_imgs.record_stream(copy_stream)
                gpu_imgs[b0:b1].copy_(pinned_imgs[b0:b1], non_blocking=True)
                ws.imgs_wave_ev[wave_idx].record(copy_stream)
            compute_stream.wait_event(ws.imgs_wave_ev[wave_idx])
            ext.colorize_all_from_zbuf(
                zbuf,
                zbuf_offsets_12[w_start : w_start + 4],
                gpu_imgs,
                img_byte_offsets[w_start : w_start + 4],
                img_pixels[w_start : w_start + 4],
                colors,
            )

        if layout in ("f16_chunks", "soa_f32"):
            pinned_inten = ws.ensure_pinned_intensity(n_points)
            np.copyto(pinned_inten.numpy(), intensity_np)
            gpu_inten = torch.empty(n_points, dtype=torch.uint8, device=device)
            with torch.cuda.stream(copy_stream):
                gpu_inten.record_stream(copy_stream)
                gpu_inten.copy_(pinned_inten, non_blocking=True)
                ws.inten_ev.record(copy_stream)
            compute_stream.wait_event(ws.inten_ev)
            intensity = gpu_inten

        if cache_sample_path is None:
            _ts, _cam, w, h, cam_offset = views[12]
            with torch.cuda.nvtx.range("construct_target"):
                raw = ext.construct_view_from_zbuf(zbuf, cam_offset, h, w, colors, intensity, out_fp16=fp16)
                return transforms(raw)

        for ts, cam, w, h, cam_offset in views:
            with torch.cuda.nvtx.range(f"construct_{ts}_{cam}"):
                raw = ext.construct_view_from_zbuf(zbuf, cam_offset, h, w, colors, intensity, out_fp16=False)
                final_tensor = transforms(raw)
            torch.save(final_tensor.cpu(), cache_sample_path / f"{cam}_{ts}.pt")

            trg_src = (
                sample_path / "target" / f"{cam}.jpg"
                if ts == "target"
                else sample_path / "input" / ts / f"{cam}.jpg"
            )
            trg = transforms(decode_camera_image(trg_src).float() / 255.0)
            torch.save(trg.cpu(), cache_sample_path / f"trg_{cam}_{ts}.pt")
    finally:
        if owns_ws:
            ws.close()

    return None
