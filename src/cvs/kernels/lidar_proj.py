"""JIT-compiled CUDA extension wrapper for fused LiDAR projection."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from types import ModuleType

from torch.utils.cpp_extension import load as load_cpp_extension

from cvs.config import ARTIFACTS_DIR

_KERNEL_SRC = Path(__file__).resolve().with_suffix(".cu")
_BUILD_DIR = ARTIFACTS_DIR / "cuda_build"


@lru_cache(maxsize=1)
def get_lidar_proj_ext() -> ModuleType:
    """Compile (once, cached under artifacts/cuda_build) and return the CUDA extension."""
    _BUILD_DIR.mkdir(parents=True, exist_ok=True)
    ext = load_cpp_extension(
        name="cvs_lidar_proj_cuda",
        sources=[str(_KERNEL_SRC)],
        build_directory=str(_BUILD_DIR),
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_75"],
        verbose=False,
    )
    assert isinstance(ext, ModuleType)
    return ext
