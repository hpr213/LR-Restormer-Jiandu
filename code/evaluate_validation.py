"""Frozen-prediction validation metrics; reads no independent test data."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from skimage.metrics import structural_similarity

from factory import sha256
from metrics import Ctx


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    inputs = np.load(args.data_dir / "val_input_path.npz", allow_pickle=False)["images"]
    targets = np.load(args.data_dir / "val_target_path.npz", allow_pickle=False)["images"]
    predictions = np.load(args.predictions, allow_pickle=False)["images"]
    assert inputs.shape == targets.shape == predictions.shape == (2464, 128, 128)
    assert predictions.dtype == np.uint8
    split = json.loads((args.data_dir / "split.json").read_text(encoding="utf-8"))
    keys = ["psnr", "ssim", "cov", "h0", "h2", "m0", "m2", "cldice", "iou"]
    rows = []
    for index, (original, target, prediction) in enumerate(zip(inputs, targets, predictions)):
        context = Ctx(target, original)
        metrics = context.full(prediction)
        metrics["ssim"] = float(structural_similarity(target, prediction, data_range=255))
        from metrics import mask
        predicted_mask = mask(prediction)
        union = context.gt | predicted_mask
        intersection = context.gt & predicted_mask
        metrics["iou"] = float(intersection.sum() / max(int(union.sum()), 1))
        rows.append({"id": split["names"][index], "source": split["sources"][index], **metrics})
    with (args.output / "per_image.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "source", *keys])
        writer.writeheader()
        writer.writerows(rows)
    summary = {key: float(np.nanmean([row[key] for row in rows])) for key in keys}
    summary["valid_coverage_images"] = int(sum(np.isfinite(row["cov"]) for row in rows))
    summary["images"] = len(rows)
    summary["sources"] = len(set(row["source"] for row in rows))
    metadata = {
        "label": args.label, "split": "validation", "prediction_sha256": sha256(args.predictions),
        "per_image_sha256": sha256(args.output / "per_image.csv"), "independent_test_used": False,
        "summary": summary,
    }
    (args.output / "summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
