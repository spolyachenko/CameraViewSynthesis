"""Unified benchmarking, profiling, and validation CLI for CameraViewSynthesis."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import html
from itertools import islice
import json
from pathlib import Path
import statistics
import subprocess
import time
from typing import Any

import torch
import torch.nn as nn

from cvs.config import (
    CACHE_DIR,
    CAMERA_NAMES,
    DEFAULT_CHECKPOINT,
    REFERENCE_DIR,
    TEST_DIR,
    TRAIN_DIR,
    make_default_transforms,
)
from cvs.data.dataset import LidarImgDataset, train_val_split
from cvs.data.projections import (
    assign_colors,
    build_depth_map,
    build_lidar_projections,
    construct_view,
    decode_camera_image,
    lidar_to_device,
    load_meta,
    project_batch,
    read_lidar,
)
from cvs.engine.trainer import validate
from cvs.models.unet import CustomUNet, load_checkpoint

# Canonical pipeline execution order & fixed colors for consistent flamegraphs
STAGE_ORDER: tuple[str, ...] = (
    "load_lidar",
    "h2d_lidar",
    "load_meta",
    "project",
    "depth_maps",
    "decode_images",
    "assign_colors",
    "construct_view",
)

STAGE_COLORS: dict[str, str] = {
    "load_lidar": "#f03b20",
    "h2d_lidar": "#fd8d3c",
    "load_meta": "#bd0026",
    "project": "#feb24c",
    "depth_maps": "#fe9929",
    "decode_images": "#fc4e2a",
    "assign_colors": "#fed976",
    "construct_view": "#e31a1c",
    "other/overhead": "#8c8c96",
}


def _profile_preproc_stages(
    sample_path: Path,
    device: torch.device,
    transforms: nn.Sequential,
    lidar_cache_dir: Path | None = CACHE_DIR,
    executor: ThreadPoolExecutor | None = None,
) -> dict[str, float]:
    """Run one sample and measure each canonical preprocessing stage in ms."""
    stages: dict[str, float] = {k: 0.0 for k in STAGE_COLORS if k != "other/overhead"}

    def sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    owns_pool = executor is None
    pool = ThreadPoolExecutor(max_workers=6) if owns_pool else executor
    try:
        t0 = time.perf_counter()
        img_futures = {
            (ts, cam): pool.submit(
                decode_camera_image, sample_path / "input" / ts / f"{cam}.jpg"
            )
            for ts in ("t0", "t1")
            for cam in CAMERA_NAMES
        }
        stages["decode_images"] += (time.perf_counter() - t0) * 1000.0

        sync(); t0 = time.perf_counter()
        xyz_np, intensity_np, is_soa = read_lidar(sample_path, cache_dir=lidar_cache_dir)
        sync(); stages["load_lidar"] += (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        xyz_T, intensity, colors = lidar_to_device(xyz_np, intensity_np, is_soa, device)
        sync(); stages["h2d_lidar"] += (time.perf_counter() - t0) * 1000.0
        n_points = xyz_T.size(1)

        t0 = time.perf_counter()
        meta = load_meta(sample_path)
        stages["load_meta"] += (time.perf_counter() - t0) * 1000.0
        trg_cam: str = meta["target_camera"]

        for ts in ("t0", "t1"):
            sync(); t0 = time.perf_counter()
            z, x, y = project_batch(xyz_T, meta, ts, list(CAMERA_NAMES), device)
            sync(); stages["project"] += (time.perf_counter() - t0) * 1000.0

            for b, cam in enumerate(CAMERA_NAMES):
                intr = meta["intrinsics"][cam]
                t0 = time.perf_counter()
                _, used_point_ids, valid_pixels = build_depth_map(
                    z[b], x[b], y[b], intr["width"], intr["height"], n_points, device
                )
                sync(); stages["depth_maps"] += (time.perf_counter() - t0) * 1000.0

                t0 = time.perf_counter()
                img_cpu = img_futures[(ts, cam)].result()
                stages["decode_images"] += (time.perf_counter() - t0) * 1000.0

                t0 = time.perf_counter()
                assign_colors(colors, img_cpu, used_point_ids, valid_pixels, device)
                sync(); stages["assign_colors"] += (time.perf_counter() - t0) * 1000.0
            del z, x, y
    finally:
        if owns_pool:
            pool.shutdown(wait=True)

    t0 = time.perf_counter()
    z, x, y = project_batch(xyz_T, meta, "target", [trg_cam], device)
    sync(); stages["project"] += (time.perf_counter() - t0) * 1000.0

    intr = meta["intrinsics"][trg_cam]
    t0 = time.perf_counter()
    depth_map, used_point_ids, valid_pixels = build_depth_map(
        z[0], x[0], y[0], intr["width"], intr["height"], n_points, device
    )
    sync(); stages["depth_maps"] += (time.perf_counter() - t0) * 1000.0
    del z, x, y

    t0 = time.perf_counter()
    _ = construct_view(
        trg_cam, meta, colors, intensity, depth_map, used_point_ids, valid_pixels, transforms, device
    )
    sync(); stages["construct_view"] += (time.perf_counter() - t0) * 1000.0
    return stages


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def _summarize(values: list[float]) -> dict[str, float]:
    return {
        "mean_ms": statistics.mean(values),
        "median_ms": statistics.median(values),
        "p95_ms": _percentile(values, 95),
        "min_ms": min(values),
        "max_ms": max(values),
    }


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def _system_metadata(device: torch.device) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device": str(device),
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        meta["gpu_name"] = props.name
        meta["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
        meta["gpu_cc"] = f"{props.major}.{props.minor}"
    return meta


def benchmark_inference(
    model: nn.Module,
    device: torch.device,
    split: str,
    num_samples: int,
    warmup_samples: int,
    nvtx: bool,
) -> dict[str, Any]:
    sample_root = TEST_DIR if split == "test" else TRAIN_DIR
    samples = sorted(p for p in sample_root.iterdir() if p.is_dir())
    if not samples:
        raise RuntimeError(f"No sample directories found in {sample_root}")

    transforms = make_default_transforms()
    model.eval()

    print(
        f"\n=== Inference Benchmark (split={split}, "
        f"warmup={warmup_samples}, samples={num_samples}) ==="
    )

    with ThreadPoolExecutor(max_workers=6) as pool:
        with torch.no_grad():
            for i in range(warmup_samples):
                sample = samples[i % len(samples)]
                x = build_lidar_projections(sample, device, transforms, executor=pool)
                assert x is not None
                _ = model(x.unsqueeze(0))

        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

        preproc_ms: list[float] = []
        forward_ms: list[float] = []
        total_ms: list[float] = []
        stage_totals: dict[str, list[float]] = {}

        with torch.no_grad():
            for i in range(num_samples):
                sample = samples[i % len(samples)]

                if nvtx and device.type == "cuda":
                    torch.cuda.nvtx.range_push(f"sample_{i}")

                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()

                x = build_lidar_projections(sample, device, transforms, executor=pool)
                assert x is not None

                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t1 = time.perf_counter()

                if nvtx and device.type == "cuda":
                    torch.cuda.nvtx.range_push("model_forward")
                _ = model(x.unsqueeze(0))
                if nvtx and device.type == "cuda":
                    torch.cuda.nvtx.range_pop()

                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t2 = time.perf_counter()

                if nvtx and device.type == "cuda":
                    torch.cuda.nvtx.range_pop()

                p_ms = (t1 - t0) * 1000.0
                f_ms = (t2 - t1) * 1000.0
                preproc_ms.append(p_ms)
                forward_ms.append(f_ms)
                total_ms.append(p_ms + f_ms)

            # Stage breakdown pass over the same samples (kept separate from wall-time pass)
            for i in range(num_samples):
                sample = samples[i % len(samples)]
                for k, v in _profile_preproc_stages(
                    sample, device, transforms, executor=pool
                ).items():
                    stage_totals.setdefault(k, []).append(v)

    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2)
        if device.type == "cuda"
        else 0.0
    )

    stages_mean = {
        k: statistics.mean(stage_totals[k])
        for k in STAGE_ORDER
        if k in stage_totals
    }

    result = {
        "split": split,
        "num_samples": num_samples,
        "warmup_samples": warmup_samples,
        "preproc": _summarize(preproc_ms),
        "forward": _summarize(forward_ms),
        "total": _summarize(total_ms),
        "stages_mean_ms": stages_mean,
        "peak_vram_mb": peak_vram_mb,
    }

    print(
        f"  Preproc: {result['preproc']['mean_ms']:.2f} ms "
        f"(median {result['preproc']['median_ms']:.2f}, p95 {result['preproc']['p95_ms']:.2f})"
    )
    print(
        f"  Forward: {result['forward']['mean_ms']:.2f} ms "
        f"(median {result['forward']['median_ms']:.2f}, p95 {result['forward']['p95_ms']:.2f})"
    )
    print(
        f"  Total:   {result['total']['mean_ms']:.2f} ms "
        f"(median {result['total']['median_ms']:.2f}, p95 {result['total']['p95_ms']:.2f})"
    )
    print(f"  Peak VRAM: {peak_vram_mb:.1f} MB")
    print("  Preprocessing stage breakdown (mean ms):")
    for stage_name, ms in stages_mean.items():
        pct = 100.0 * ms / max(result["preproc"]["mean_ms"], 1e-6)
        print(f"    - {stage_name:<16s}: {ms:8.2f} ms ({pct:5.1f}%)")
    return result


def benchmark_train(
    device: torch.device,
    train_batches: int,
    warmup_batches: int,
    batch_size: int,
    num_workers: int,
    nvtx: bool,
) -> dict[str, Any]:
    transforms = make_default_transforms()
    dataset = LidarImgDataset(
        sample_path=TRAIN_DIR, cache_path=CACHE_DIR, transforms=transforms
    )
    train_loader, _ = train_val_split(
        dataset,
        seed=42,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    model = CustomUNet(depth=4, input_dim=6).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.L1Loss()

    print(
        f"\n=== Training Benchmark (batch_size={batch_size}, workers={num_workers}, "
        f"warmup={warmup_batches}, batches={train_batches}) ==="
    )

    model.train()
    for x, y in islice(train_loader, warmup_batches):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    batches_run = 0
    samples_run = 0
    for x, y in islice(train_loader, train_batches):
        if nvtx and device.type == "cuda":
            torch.cuda.nvtx.range_push("train_step")
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        _ = loss.item()  # mirrors baseline loop sync
        if nvtx and device.type == "cuda":
            torch.cuda.nvtx.range_pop()
        batches_run += 1
        samples_run += x.size(0)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_s = time.perf_counter() - t0
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2)
        if device.type == "cuda"
        else 0.0
    )

    result = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "batches": batches_run,
        "elapsed_s": elapsed_s,
        "ms_per_batch": (elapsed_s * 1000.0) / max(batches_run, 1),
        "samples_per_sec": samples_run / max(elapsed_s, 1e-9),
        "peak_vram_mb": peak_vram_mb,
    }
    print(f"  Batch time:  {result['ms_per_batch']:.2f} ms/batch")
    print(f"  Throughput:  {result['samples_per_sec']:.2f} samples/sec")
    print(f"  Peak VRAM:   {peak_vram_mb:.1f} MB")
    return result


def benchmark_validate(
    model: nn.Module,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    max_batches: int | None,
) -> dict[str, Any]:
    transforms = make_default_transforms()
    dataset = LidarImgDataset(
        sample_path=TRAIN_DIR, cache_path=CACHE_DIR, transforms=transforms
    )
    _, val_loader = train_val_split(
        dataset,
        seed=42,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    n_batches = min(len(val_loader), max_batches) if max_batches is not None else len(val_loader)
    print(f"\n=== Validation L1 (batches={n_batches}/{len(val_loader)}) ===")

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    mean_l1 = validate(model, val_loader, device, max_batches=max_batches)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_s = time.perf_counter() - t0

    result = {
        "batches": n_batches,
        "mean_l1": mean_l1,
        "elapsed_s": elapsed_s,
    }
    print(f"  Mean L1: {mean_l1:.8f} ({elapsed_s:.2f} s)")
    return result


def generate_golden_reference(
    checkpoint: Path,
    device: torch.device,
    split: str = "test",
) -> None:
    """Save golden baseline projection + model output for equivalence testing."""
    sample_root = TEST_DIR if split == "test" else TRAIN_DIR
    sample = sorted(p for p in sample_root.iterdir() if p.is_dir())[0]
    transforms = make_default_transforms()
    model = load_checkpoint(checkpoint, device=device)

    with torch.no_grad():
        proj = build_lidar_projections(sample, device, transforms)
        assert proj is not None
        pred = model(proj.unsqueeze(0)).squeeze(0)

    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    proj_path = REFERENCE_DIR / "baseline_proj_sample0.pt"
    pred_path = REFERENCE_DIR / "baseline_pred_sample0.pt"
    meta_path = REFERENCE_DIR / "baseline_meta.json"

    torch.save(proj.cpu(), proj_path)
    torch.save(pred.cpu(), pred_path)
    meta_path.write_text(
        json.dumps(
            {
                "sample_name": sample.name,
                "split": split,
                "git_commit": _git_commit(),
                "proj_shape": list(proj.shape),
                "pred_shape": list(pred.shape),
            },
            indent=2,
        )
    )
    print(f"Saved golden reference for {sample.name} -> {REFERENCE_DIR}")


def print_comparison(current: dict[str, Any], baseline_path: Path) -> None:
    baseline = json.loads(baseline_path.read_text())
    print(f"\n=== Comparison vs {baseline_path.name} ===")
    print("| Metric | Baseline | Current | Delta | Speedup |")
    print("|---|---:|---:|---:|---:|")

    def row(label: str, base_val: float | None, cur_val: float | None, unit: str, higher_is_better: bool = False):
        if base_val is None or cur_val is None:
            return
        delta = cur_val - base_val
        if higher_is_better:
            speedup = f"{cur_val / max(base_val, 1e-9):.2f}x"
        else:
            speedup = f"{base_val / max(cur_val, 1e-9):.2f}x"
        print(f"| {label} | {base_val:.2f} {unit} | {cur_val:.2f} {unit} | {delta:+.2f} {unit} | {speedup} |")

    if "inference" in current and "inference" in baseline:
        ci, bi = current["inference"], baseline["inference"]
        row("Infer Preproc (mean)", bi["preproc"]["mean_ms"], ci["preproc"]["mean_ms"], "ms")
        row("Infer Forward (mean)", bi["forward"]["mean_ms"], ci["forward"]["mean_ms"], "ms")
        row("Infer Total (mean)", bi["total"]["mean_ms"], ci["total"]["mean_ms"], "ms")
        row("Infer Total (p95)", bi["total"]["p95_ms"], ci["total"]["p95_ms"], "ms")
        row("Infer Peak VRAM", bi["peak_vram_mb"], ci["peak_vram_mb"], "MB")

    if "train" in current and "train" in baseline:
        ct, bt = current["train"], baseline["train"]
        row("Train Batch Time", bt["ms_per_batch"], ct["ms_per_batch"], "ms")
        row("Train Throughput", bt["samples_per_sec"], ct["samples_per_sec"], "img/s", higher_is_better=True)
        row("Train Peak VRAM", bt["peak_vram_mb"], ct["peak_vram_mb"], "MB")

    if "validate" in current and "validate" in baseline:
        cv, bv = current["validate"], baseline["validate"]
        l1_delta = cv["mean_l1"] - bv["mean_l1"]
        pct = 100.0 * (cv["mean_l1"] / max(bv["mean_l1"], 1e-12) - 1.0)
        print(
            f"| Val Mean L1 | {bv['mean_l1']:.6f} | {cv['mean_l1']:.6f} | "
            f"{l1_delta:+.6f} ({pct:+.2f}%) | - |"
        )


def write_flamegraph_svg(report: dict[str, Any], out_path: Path, title: str | None = None) -> None:
    """Render a Brendan Gregg-style stacked SVG flamegraph from an inference report."""
    inf = report.get("inference")
    if not inf:
        raise RuntimeError("Report has no 'inference' section to render a flamegraph.")

    total_ms = float(inf["total"]["mean_ms"])
    preproc_ms = float(inf["preproc"]["mean_ms"])
    forward_ms = float(inf["forward"]["mean_ms"])
    stages: dict[str, float] = inf.get("stages_mean_ms", {})

    # Canonicalize any legacy stage keys and preserve fixed pipeline execution order
    legacy_map = {
        "load_npz": "load_lidar",
        "project_batch": "project",
        "project_target": "project",
        "color_assign": "assign_colors",
        "construct_target": "construct_view",
    }
    canon_stages: dict[str, float] = {}
    for k, v in stages.items():
        ck = legacy_map.get(k, k)
        canon_stages[ck] = canon_stages.get(ck, 0.0) + float(v)

    ordered_keys = [k for k in STAGE_ORDER if k in canon_stages] + [
        k for k in canon_stages if k not in STAGE_ORDER
    ]
    stages = {k: canon_stages[k] for k in ordered_keys}

    stage_sum = sum(stages.values())
    other_preproc = max(0.0, preproc_ms - stage_sum)

    level0 = [("Inference Total", 0.0, total_ms, "#d95f02")]
    level1 = [
        ("Preproc", 0.0, preproc_ms, "#e66101"),
        ("Forward", preproc_ms, forward_ms, "#3182bd"),
    ]

    level2: list[tuple[str, float, float, str]] = []
    cursor = 0.0
    for name, ms in stages.items():
        level2.append((name, cursor, float(ms), STAGE_COLORS.get(name, "#8c8c96")))
        cursor += float(ms)
    if other_preproc > 0.5:
        level2.append(("other/overhead", cursor, other_preproc, STAGE_COLORS["other/overhead"]))

    levels = [level0, level1, level2]
    legend_items = level2 + [("Forward", preproc_ms, forward_ms, "#3182bd")]

    width = 1000
    pad_x = 18
    bar_w = width - 2 * pad_x
    row_h = 28
    row_gap = 2
    header_h = 44
    graph_h = len(levels) * (row_h + row_gap)
    legend_cols = 2
    legend_rows = (len(legend_items) + legend_cols - 1) // legend_cols
    legend_row_h = 22
    legend_top_pad = 24
    legend_h = legend_top_pad + legend_rows * legend_row_h + 14
    height = header_h + graph_h + legend_h

    chart_title = title or (
        f"Inference Flamegraph "
        f"(mean {total_ms:.2f} ms, p95 {inf['total']['p95_ms']:.2f} ms)"
    )

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">',
        f'<rect width="{width}" height="{height}" fill="#141418" rx="6"/>',
        f'<text x="{pad_x}" y="28" fill="#f0f0f5" font-size="14" font-weight="600">'
        f"{html.escape(chart_title)}</text>",
    ]

    # Flamegraph grows upward: level 0 at bottom of graph area, level 2 at top
    base_y = header_h + graph_h - row_h
    for lvl_idx, spans in enumerate(levels):
        y = base_y - lvl_idx * (row_h + row_gap)
        for name, start_ms, dur_ms, color in spans:
            if dur_ms <= 0 or total_ms <= 0:
                continue
            x = pad_x + (start_ms / total_ms) * bar_w
            w = max(1.0, (dur_ms / total_ms) * bar_w)
            pct = 100.0 * dur_ms / total_ms
            tip = f"{name}: {dur_ms:.2f} ms ({pct:.1f}%)"
            label = f"{name} ({dur_ms:.1f} ms, {pct:.1f}%)"
            short_label = f"{name} ({pct:.1f}%)"

            lines.append("<g>")
            lines.append(f"<title>{html.escape(tip)}</title>")
            lines.append(
                f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{row_h}" '
                f'fill="{color}" stroke="#141418" stroke-width="1" rx="2"/>'
            )
            chosen = ""
            char_w = 7.0
            if w >= len(label) * char_w + 10:
                chosen = label
            elif w >= len(short_label) * char_w + 10:
                chosen = short_label
            elif w >= len(name) * char_w + 8:
                chosen = name
            elif w >= 36:
                max_chars = max(2, int((w - 10) / char_w) - 1)
                chosen = name[:max_chars] + "…"
            if chosen:
                lines.append(
                    f'<text x="{x + 5:.2f}" y="{y + 18}" fill="#111111" '
                    f'font-size="11.5" font-weight="600">{html.escape(chosen)}</text>'
                )
            lines.append("</g>")

    # Clean 2-column aligned legend in fixed pipeline order
    divider_y = header_h + graph_h + 10
    lines.append(
        f'<line x1="{pad_x}" y1="{divider_y}" x2="{width - pad_x}" y2="{divider_y}" '
        f'stroke="#2a2a35" stroke-width="1"/>'
    )
    legend_y0 = header_h + graph_h + legend_top_pad + 6
    col_w = bar_w / legend_cols
    for idx, (name, _, dur_ms, color) in enumerate(legend_items):
        col = idx // legend_rows
        row = idx % legend_rows
        lx = pad_x + col * col_w
        ly = legend_y0 + row * legend_row_h
        pct = 100.0 * dur_ms / max(total_ms, 1e-9)
        lines.append(
            f'<rect x="{lx:.1f}" y="{ly - 10}" width="11" height="11" fill="{color}" rx="2"/>'
        )
        lines.append(
            f'<text x="{lx + 18:.1f}" y="{ly}" fill="#e2e2ec" font-size="12">'
            f"{html.escape(name)}</text>"
        )
        lines.append(
            f'<text x="{lx + col_w - 28:.1f}" y="{ly}" fill="#a6a6b8" font-size="12" '
            f'text-anchor="end">{dur_ms:7.2f} ms ({pct:4.1f}%)</text>'
        )

    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    print(f"Saved flamegraph SVG -> {out_path}")


def _canonicalize_stages(stages: dict[str, float]) -> dict[str, float]:
    legacy_map = {
        "load_npz": "load_lidar",
        "project_batch": "project",
        "project_target": "project",
        "color_assign": "assign_colors",
        "construct_target": "construct_view",
    }
    canon: dict[str, float] = {}
    for k, v in stages.items():
        ck = legacy_map.get(k, k)
        canon[ck] = canon.get(ck, 0.0) + float(v)
    ordered = [k for k in STAGE_ORDER if k in canon] + [k for k in canon if k not in STAGE_ORDER]
    return {k: canon[k] for k in ordered}


def write_progress_svg(
    step_entries: list[tuple[str, Path]],
    out_path: Path,
    title: str = "Step-by-Step Inference Latency Breakdown",
) -> None:
    """Render a stacked bar SVG showing latency reduction across optimization steps."""
    if not step_entries:
        raise RuntimeError("No step JSONs provided for progress plot.")

    rows = []
    for label, json_path in step_entries:
        rep = json.loads(json_path.read_text())
        inf = rep["inference"]
        total_ms = float(inf["total"]["mean_ms"])
        preproc_ms = float(inf["preproc"]["mean_ms"])
        forward_ms = float(inf["forward"]["mean_ms"])
        stages = _canonicalize_stages(inf.get("stages_mean_ms", {}))
        other_ms = max(0.0, preproc_ms - sum(stages.values()))
        rows.append((label, total_ms, preproc_ms, forward_ms, stages, other_ms))

    base_total = rows[0][1]
    max_total = max(r[1] for r in rows)
    # Round y-axis top up cleanly to a nice step
    y_step = 200.0 if max_total <= 1600 else 500.0
    y_max = (int(max_total // y_step) + 1) * y_step

    width = 1000
    pad_l = 72
    pad_r = 210
    pad_t = 58
    pad_b = 58
    plot_w = width - pad_l - pad_r
    plot_h = 320
    height = pad_t + plot_h + pad_b

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">',
        f'<rect width="{width}" height="{height}" fill="#141418" rx="6"/>',
        f'<text x="{pad_l}" y="30" fill="#f0f0f5" font-size="14" font-weight="600">'
        f"{html.escape(title)}</text>",
    ]

    # Horizontal grid lines & Y-axis ticks
    n_ticks = int(y_max // y_step)
    for t in range(n_ticks + 1):
        val = t * y_step
        y = pad_t + plot_h - (val / y_max) * plot_h
        lines.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + plot_w}" y2="{y:.1f}" '
            f'stroke="#252530" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{pad_l - 10}" y="{y + 4:.1f}" fill="#9a9aae" font-size="11" '
            f'text-anchor="end">{val:.0f} ms</text>'
        )

    # Execution order top-to-bottom in both bar stack and legend
    legend_keys = list(STAGE_ORDER) + ["other/overhead", "Forward"]
    stack_keys = list(reversed(legend_keys))  # bottom-up draw order -> top-to-bottom visual order
    colors = {"Forward": "#3182bd", **STAGE_COLORS}
    n_bars = len(rows)
    slot_w = plot_w / max(n_bars, 1)
    bar_w = min(96.0, slot_w * 0.56)

    for idx, (label, total_ms, _, forward_ms, stages, other_ms) in enumerate(rows):
        cx = pad_l + (idx + 0.5) * slot_w
        bx = cx - bar_w / 2.0
        cur_ms = 0.0

        values = {"Forward": forward_ms, **stages, "other/overhead": other_ms}
        for key in stack_keys:
            val = values.get(key, 0.0)
            if val <= 0.1:
                continue
            y_bot = pad_t + plot_h - (cur_ms / y_max) * plot_h
            y_top = pad_t + plot_h - ((cur_ms + val) / y_max) * plot_h
            h = max(1.0, y_bot - y_top)
            lines.append("<g>")
            lines.append(f"<title>{html.escape(f'{label} — {key}: {val:.2f} ms')}</title>")
            lines.append(
                f'<rect x="{bx:.1f}" y="{y_top:.1f}" width="{bar_w:.1f}" height="{h:.1f}" '
                f'fill="{colors.get(key, "#8c8c96")}" stroke="#141418" stroke-width="0.8"/>'
            )
            lines.append("</g>")
            cur_ms += val

        # Total ms + speedup annotation above bar
        top_y = pad_t + plot_h - (total_ms / y_max) * plot_h
        speedup = base_total / max(total_ms, 1e-9)
        top_text = f"{total_ms:.0f} ms" if idx == 0 else f"{total_ms:.0f} ms ({speedup:.2f}x)"
        lines.append(
            f'<text x="{cx:.1f}" y="{top_y - 8:.1f}" fill="#f0f0f5" font-size="11.5" '
            f'font-weight="600" text-anchor="middle">{html.escape(top_text)}</text>'
        )

        # X-axis label (split on ': ' into 2 lines if needed)
        parts = label.split(": ", 1)
        lines.append(
            f'<text x="{cx:.1f}" y="{pad_t + plot_h + 20}" fill="#e2e2ec" font-size="11.5" '
            f'font-weight="600" text-anchor="middle">{html.escape(parts[0])}</text>'
        )
        if len(parts) > 1:
            lines.append(
                f'<text x="{cx:.1f}" y="{pad_t + plot_h + 36}" fill="#9a9aae" font-size="10.5" '
                f'text-anchor="middle">{html.escape(parts[1])}</text>'
            )

    # Right-hand vertical legend in exact execution order (matches bar top-to-bottom)
    lx = pad_l + plot_w + 22
    ly0 = pad_t + 8
    for i, key in enumerate(legend_keys):
        ly = ly0 + i * 24
        lines.append(
            f'<rect x="{lx}" y="{ly - 10}" width="12" height="12" fill="{colors[key]}" rx="2"/>'
        )
        lines.append(
            f'<text x="{lx + 18}" y="{ly}" fill="#d8d8e6" font-size="11.5">{html.escape(key)}</text>'
        )

    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    print(f"Saved progress SVG -> {out_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CameraViewSynthesis benchmark suite")
    p.add_argument(
        "--mode",
        choices=("inference", "train", "validate", "all"),
        default="all",
        help="Which benchmark sections to run",
    )
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--split", choices=("test", "train"), default="test")
    p.add_argument("--num-samples", type=int, default=15)
    p.add_argument("--warmup-samples", type=int, default=3)
    p.add_argument("--train-batches", type=int, default=50)
    p.add_argument("--warmup-batches", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--val-max-batches", type=int, default=None)
    p.add_argument("--nvtx", action="store_true", help="Emit NVTX ranges for nsys")
    p.add_argument("--save", type=Path, default=None, help="Save JSON report to path")
    p.add_argument("--compare", type=Path, default=None, help="Compare against baseline JSON")
    p.add_argument("--flamegraph", type=Path, default=None, help="Render SVG flamegraph to path")
    p.add_argument("--from-json", type=Path, default=None, help="Load existing report JSON instead of running benchmarks")
    p.add_argument("--progress-plot", type=Path, default=None, help="Render step-by-step stacked latency SVG to path")
    p.add_argument(
        "--steps",
        nargs="+",
        default=None,
        help="List of 'Label=path.json' entries for --progress-plot",
    )
    p.add_argument(
        "--generate-reference",
        action="store_true",
        help="Generate golden baseline reference tensor for tests/test_projections.py and exit",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.generate_reference:
        generate_golden_reference(args.checkpoint, device=device, split=args.split)
        return

    if args.progress_plot is not None:
        if not args.steps:
            raise ValueError("--progress-plot requires --steps 'Label=path.json' ...")
        entries = []
        for item in args.steps:
            label, path_str = item.split("=", 1)
            entries.append((label, Path(path_str)))
        write_progress_svg(entries, args.progress_plot)
        return

    if args.from_json is not None:
        report = json.loads(args.from_json.read_text())
        if args.flamegraph is not None:
            write_flamegraph_svg(report, args.flamegraph)
        if args.compare is not None:
            print_comparison(report, args.compare)
        return

    report: dict[str, Any] = {
        "system": _system_metadata(device),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }

    model = None
    if args.mode in ("inference", "validate", "all"):
        model = load_checkpoint(args.checkpoint, device=device)

    if args.mode in ("inference", "all"):
        assert model is not None
        report["inference"] = benchmark_inference(
            model=model,
            device=device,
            split=args.split,
            num_samples=args.num_samples,
            warmup_samples=args.warmup_samples,
            nvtx=args.nvtx,
        )

    if args.mode in ("train", "all"):
        report["train"] = benchmark_train(
            device=device,
            train_batches=args.train_batches,
            warmup_batches=args.warmup_batches,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            nvtx=args.nvtx,
        )

    if args.mode in ("validate", "all"):
        assert model is not None
        report["validate"] = benchmark_validate(
            model=model,
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_batches=args.val_max_batches,
        )

    if args.save is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(report, indent=2))
        print(f"\nSaved benchmark report -> {args.save}")

    if args.flamegraph is not None:
        write_flamegraph_svg(report, args.flamegraph)

    if args.compare is not None:
        print_comparison(report, args.compare)


if __name__ == "__main__":
    main()
