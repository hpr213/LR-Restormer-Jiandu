"""Independent test evaluation for a fully trained external baseline."""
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
    parser.add_argument("--arch", choices=("swinir", "uformer", "mirnetv2", "nafnet32"), required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    status = json.loads((args.run_dir / "status.json").read_text())
    if not status.get("complete") or status.get("step") != 12000:
        raise ValueError(f"External training is not complete: {status}")
    checkpoint = args.run_dir / "best.pth"
    protocol = load_protocol()
    model = make_model(args.arch, args.seed, protocol).cuda()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    inputs = read_images(args.data_dir, "test_input_path", 2296)
    predictions, seconds = predict_uint8(model, inputs, args.batch)
    targets = np.load(args.data_dir / "test_target_path.npz", allow_pickle=False)["images"]
    originals = np.load(args.data_dir / "test_input_path.npz", allow_pickle=False)["images"]
    if originals.shape != targets.shape or predictions.shape != targets.shape:
        raise ValueError("Test array shape mismatch")
    args.output.mkdir(parents=True, exist_ok=True)
    prediction_path = args.output / "test_predictions.npz"
    atomic_npz(prediction_path, predictions)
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
    metadata = {
        "label": f"{args.arch}_seed{args.seed}_independent_test_full_12k",
        "split": "independent_test",
        "independent_test_used": True,
        "test_used_for_training_tuning_or_selection": False,
        "arch": args.arch,
        "seed": args.seed,
        "training_updates": status["step"],
        "best_validation_step": status["best_step"],
        "best_validation_psnr": status["best_psnr"],
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
        "external_test_plan_sha256": sha256(args.plan),
        "prediction_sha256": sha256(prediction_path),
        "per_image_sha256": sha256(args.output / "per_image.csv"),
        "inference_seconds": seconds,
        "test_input_sha256": sha256(args.data_dir / "test_input_path.npz"),
        "test_target_sha256": sha256(args.data_dir / "test_target_path.npz"),
        "source_group_bootstrap": "not_available: no test source manifest was supplied",
        "summary": summary,
    }
    (args.output / "summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
