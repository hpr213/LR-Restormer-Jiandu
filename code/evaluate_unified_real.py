"""Run a frozen unified 1,000-step checkpoint on 514 real retrieval queries."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from factory import load_protocol, make_model, read_images, sha256
from train import atomic_npz, predict_uint8


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    status = json.loads((args.run_dir / "status.json").read_text())
    if not status.get("complete") or status.get("step") != 1000 or status.get("schedule_steps") != 1000:
        raise ValueError("Wrong training status or schedule")
    checkpoint = args.run_dir / "best.pth"
    model = make_model(args.arch, args.seed, load_protocol()).cuda().eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    inputs = read_images(args.data_dir, "real_input", 514)
    predictions, seconds = predict_uint8(model, inputs, args.batch)
    if predictions.shape != (514, 128, 128) or predictions.dtype != np.uint8:
        raise ValueError("Unexpected real prediction array")
    args.output.mkdir(parents=True, exist_ok=True)
    prediction_path = args.output / "real_predictions.npz"
    atomic_npz(prediction_path, predictions)
    metadata = {
        "label": args.run_dir.name + "_real_queries",
        "split": "real_retrieval_queries",
        "images": 514,
        "arch": args.arch,
        "seed": args.seed,
        "training_updates": status["step"],
        "schedule_steps": status["schedule_steps"],
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
        "prediction_sha256": sha256(prediction_path),
        "real_input_sha256": sha256(args.data_dir / "real_input.npz"),
        "real_reference_sha256": sha256(args.data_dir / "real_ref.npz"),
        "real_manifest_sha256": sha256(args.data_dir / "real_manifest.json"),
        "inference_seconds": seconds,
        "pixel_aligned_ground_truth": False,
        "psnr_ssim_computed": False,
        "reason_no_psnr_ssim": "real_ref contains non-pixel-aligned same-character references, not pixel-aligned ground truth",
    }
    (args.output / "summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
