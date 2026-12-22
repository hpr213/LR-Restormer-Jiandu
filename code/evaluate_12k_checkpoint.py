"""Evaluate a frozen 12,000-step checkpoint on independent test or real queries."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from skimage.metrics import structural_similarity

from factory import load_protocol, make_model, read_images, sha256
from metrics import Ctx, mask
from train import atomic_npz, predict_uint8


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kind", choices=("test", "real"), required=True)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    status = json.loads((args.run_dir / "status.json").read_text())
    if not status.get("complete") or status.get("step") != 12000 or status.get("schedule_steps", 12000) != 12000:
        raise ValueError(f"Not a complete 12,000-step checkpoint: {status}")
    checkpoint = args.run_dir / "best.pth"
    model = make_model(args.arch, args.seed, load_protocol()).cuda().eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    count = 2296 if args.kind == "test" else 514
    inputs = read_images(args.data_dir, "test_input_path" if args.kind == "test" else "real_input", count)
    predictions, seconds = predict_uint8(model, inputs, args.batch)
    if predictions.shape != (count, 128, 128) or predictions.dtype != np.uint8:
        raise ValueError("Unexpected prediction array")
    args.output.mkdir(parents=True, exist_ok=True)
    prediction_path = args.output / f"{args.kind}_predictions.npz"
    atomic_npz(prediction_path, predictions)
    metadata = {
        "label": args.run_dir.name + "_" + args.kind,
        "arch": args.arch, "seed": args.seed,
        "training_updates": status["step"], "schedule_steps": status.get("schedule_steps", 12000),
        "best_validation_step": status["best_step"], "best_validation_psnr": status["best_psnr"],
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
        "prediction_sha256": sha256(prediction_path), "inference_seconds": seconds,
    }
    if args.kind == "real":
        metadata.update({
            "split": "real_retrieval_queries", "images": 514,
            "real_input_sha256": sha256(args.data_dir / "real_input.npz"),
            "real_reference_sha256": sha256(args.data_dir / "real_ref.npz"),
            "real_manifest_sha256": sha256(args.data_dir / "real_manifest.json"),
            "pixel_aligned_ground_truth": False, "psnr_ssim_computed": False,
            "reason_no_psnr_ssim": "real_ref contains non-pixel-aligned same-character references, not pixel-aligned ground truth",
        })
    else:
        targets = np.load(args.data_dir / "test_target_path.npz", allow_pickle=False)["images"]
        originals = np.load(args.data_dir / "test_input_path.npz", allow_pickle=False)["images"]
        keys = ["psnr", "ssim", "cov", "h0", "h2", "m0", "m2", "cldice", "iou"]
        rows = []
        for index, (original, target, prediction) in enumerate(zip(originals, targets, predictions)):
            context = Ctx(target, original)
            metrics = context.full(prediction)
            metrics["ssim"] = float(structural_similarity(target, prediction, data_range=255))
            predicted_mask = mask(prediction)
            union = context.gt | predicted_mask
            intersection = context.gt & predicted_mask
            metrics["iou"] = float(intersection.sum() / max(int(union.sum()), 1))
            rows.append({"id": f"test_{index:05d}", **metrics})
        with (args.output / "per_image.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["id", *keys])
            writer.writeheader()
            writer.writerows(rows)
        summary = {key: float(np.nanmean([row[key] for row in rows])) for key in keys}
        summary["valid_coverage_images"] = int(sum(np.isfinite(row["cov"]) for row in rows))
        summary["images"] = len(rows)
        metadata.update({
            "split": "independent_test", "independent_test_used": True,
            "test_used_for_training_tuning_or_selection": False,
            "prediction_sha256": sha256(prediction_path),
            "per_image_sha256": sha256(args.output / "per_image.csv"),
            "test_input_sha256": sha256(args.data_dir / "test_input_path.npz"),
            "test_target_sha256": sha256(args.data_dir / "test_target_path.npz"),
            "summary": summary,
        })
    (args.output / "summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
