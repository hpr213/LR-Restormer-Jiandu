"""Measure frozen Restormer/LR-K3 complexity, latency and peak inference memory."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time

import torch
from thop import profile

from factory import load_protocol, make_model, sha256


def load_model(model_name: str, seed: int, batch_dir: Path):
    frozen = json.loads((batch_dir / "frozen_k3.json").read_text())
    record = next(row for row in frozen["records"] if row["seed"] == seed)
    arch = "restormer" if model_name == "restormer" else frozen["selected_arch"]
    test_summary = json.loads((batch_dir / "test_frozen" / f"{model_name}_s{seed}" / "summary.json").read_text())
    checkpoint = Path(test_summary["checkpoint"])
    if sha256(checkpoint) != test_summary["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint hash mismatch: {checkpoint}")
    model = make_model(arch, seed, load_protocol()).cuda().eval()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model, checkpoint, test_summary


@torch.inference_mode()
def benchmark(model, batch: int, warmup: int, repeats: int) -> dict:
    image = torch.rand((batch, 1, 128, 128), device="cuda", dtype=torch.float32)
    for _ in range(warmup):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(image)
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(image)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    mean_seconds = statistics.mean(times)
    torch.cuda.reset_peak_memory_stats()
    for _ in range(20):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(image)
    torch.cuda.synchronize()
    return {
        "batch_size": batch,
        "warmup_iterations": warmup,
        "timed_iterations": repeats,
        "memory_measurement_iterations": 20,
        "mean_iteration_seconds": mean_seconds,
        "sample_sd_iteration_seconds": statistics.stdev(times),
        "median_iteration_seconds": statistics.median(times),
        "latency_ms_per_image": mean_seconds * 1000 / batch,
        "throughput_images_per_second": batch / mean_seconds,
        "peak_allocated_mib_including_model": torch.cuda.max_memory_allocated() / 1024**2,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("restormer", "k3"), required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--batch-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--complexity", action="store_true")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model, checkpoint, test_summary = load_model(args.model, args.seed, args.batch_dir)
    result = {
        "model": args.model,
        "architecture": test_summary["arch"],
        "seed": args.seed,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": test_summary["checkpoint_sha256"],
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "input_shape_per_image": [1, 128, 128],
        "input_distribution": "uniform_random_[0,1]",
        "precision": "bfloat16 autocast; float32 inputs and outputs",
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "model_allocated_mib_before_inputs": torch.cuda.memory_allocated() / 1024**2,
    }
    if args.complexity:
        image = torch.rand((1, 1, 128, 128), device="cuda", dtype=torch.float32)
        macs, parameters_from_thop = profile(model, inputs=(image,), verbose=False)
        result["complexity"] = {
            "tool": "thop",
            "input_shape": [1, 1, 128, 128],
            "macs": int(macs),
            "gmacs": float(macs / 1e9),
            "estimated_gflops_2_per_mac": float(2 * macs / 1e9),
            "parameters_from_thop": int(parameters_from_thop),
            "convention": "THOP module-level estimate; FLOPs=2*MACs; elementwise/control operations may not be fully counted",
        }
    result["batch1"] = benchmark(model, batch=1, warmup=30, repeats=100)
    result["batch8"] = benchmark(model, batch=8, warmup=10, repeats=50)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
