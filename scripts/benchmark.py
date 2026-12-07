"""Unified benchmarking, profiling, and validation CLI for CameraViewSynthesis."""

from __future__ import annotations

import argparse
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
    DEFAULT_CHECKPOINT,
    REFERENCE_DIR,
    TEST_DIR,
    TRAIN_DIR,
    make_default_transforms,
)
from cvs.data.dataset import LidarImgDataset, train_val_split
from cvs.data.projections import PROJECTION_BACKENDS, build_lidar_projections
from cvs.engine.trainer import validate
from cvs.models.unet import CustomUNet, load_checkpoint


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
    backend: str,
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
        f"\n=== Inference Benchmark (backend={backend}, split={split}, "
        f"warmup={warmup_samples}, samples={num_samples}) ==="
    )

    with torch.no_grad():
        for i in range(warmup_samples):
            sample = samples[i % len(samples)]
            x = build_lidar_projections(sample, device, transforms, backend=backend)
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
            sample_stages: dict[str, float] = {}

            if nvtx and device.type == "cuda":
                torch.cuda.nvtx.range_push(f"sample_{i}")

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()

            x = build_lidar_projections(
                sample,
                device,
                transforms,
                backend=backend,
                timings=sample_stages,
                nvtx=nvtx,
            )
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
            for k, v in sample_stages.items():
                stage_totals.setdefault(k, []).append(v)

    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2)
        if device.type == "cuda"
        else 0.0
    )

    stages_mean = {
        k: statistics.mean(v)
        for k, v in sorted(
            stage_totals.items(), key=lambda kv: statistics.mean(kv[1]), reverse=True
        )
    }

    result = {
        "backend": backend,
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
        print(f"    - {stage_name:<18s}: {ms:8.2f} ms ({pct:5.1f}%)")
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
        proj = build_lidar_projections(sample, device, transforms, backend="baseline")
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

    # Build stack levels bottom-up (level 0 = root at bottom, level 2 = leaves on top)
    stage_sum = sum(stages.values())
    other_preproc = max(0.0, preproc_ms - stage_sum)

    level0 = [("Inference Total", 0.0, total_ms, "#d95f02")]
    level1 = [
        ("Preproc", 0.0, preproc_ms, "#e66101"),
        ("Forward", preproc_ms, forward_ms, "#3182bd"),
    ]

    palette = [
        "#f03b20",
        "#fd8d3c",
        "#fe9929",
        "#feb24c",
        "#fed976",
        "#fc4e2a",
        "#e31a1c",
        "#ffeda0",
        "#bd0026",
    ]
    level2: list[tuple[str, float, float, str]] = []
    cursor = 0.0
    for idx, (name, ms) in enumerate(stages.items()):
        level2.append((name, cursor, float(ms), palette[idx % len(palette)]))
        cursor += float(ms)
    if other_preproc > 0.5:
        level2.append(("other/overhead", cursor, other_preproc, "#bdbdbd"))

    levels = [level0, level1, level2]

    width = 1000
    pad_x = 16
    bar_w = width - 2 * pad_x
    row_h = 28
    row_gap = 2
    header_h = 44
    legend_rows = (len(level2) + 2) // 3
    legend_h = 22 + legend_rows * 20 + 12
    graph_h = len(levels) * (row_h + row_gap)
    height = header_h + graph_h + legend_h

    chart_title = title or (
        f"Inference Flamegraph — backend={inf['backend']} "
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
            # Render full/short/truncated label that fits inside the bar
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

    # Compact legend underneath for all leaf spans + Forward
    legend_items = level2 + [("Forward", preproc_ms, forward_ms, "#3182bd")]
    legend_rows_actual = (len(legend_items) + 2) // 3
    if legend_rows_actual != legend_rows:
        height = header_h + graph_h + 22 + legend_rows_actual * 20 + 12
        lines[0] = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">'
        )
        lines[1] = f'<rect width="{width}" height="{height}" fill="#141418" rx="6"/>'

    legend_y0 = header_h + graph_h + 24
    col_w = bar_w / 3.0
    for idx, (name, _, dur_ms, color) in enumerate(legend_items):
        col = idx % 3
        row = idx // 3
        lx = pad_x + col * col_w
        ly = legend_y0 + row * 20
        pct = 100.0 * dur_ms / max(total_ms, 1e-9)
        lines.append(
            f'<rect x="{lx:.1f}" y="{ly - 10}" width="11" height="11" fill="{color}" rx="2"/>'
        )
        lines.append(
            f'<text x="{lx + 16:.1f}" y="{ly}" fill="#d0d0dc" font-size="11.5">'
            f"{html.escape(f'{name}: {dur_ms:.2f} ms ({pct:.1f}%)')}</text>"
        )

    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    print(f"Saved flamegraph SVG -> {out_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CameraViewSynthesis benchmark suite")
    p.add_argument(
        "--mode",
        choices=("inference", "train", "validate", "all"),
        default="all",
        help="Which benchmark sections to run",
    )
    p.add_argument(
        "--backend",
        choices=sorted(PROJECTION_BACKENDS),
        default="baseline",
        help="Projection backend for inference benchmark",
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
            backend=args.backend,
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
