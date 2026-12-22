"""Frozen-prediction sensitivity analysis for C/H0/H2 at ink-mask offsets 25/35/45."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from skimage.morphology import skeletonize

from factory import sha256
from metrics import hm, mask


def summarize(originals, targets, predictions, offset):
    rows = []
    for index, (original, target, prediction) in enumerate(zip(originals, targets, predictions)):
        gt = mask(target, offset=offset)
        inp = mask(original, offset=offset)
        pred = mask(prediction, offset=offset)
        den = max(int(gt.sum()), 1)
        lost = skeletonize(gt) & ~inp
        h0 = float((pred & ~gt).sum() / den)
        h2 = hm(gt, pred, 2)[0]
        cov = float((pred & lost).sum() / lost.sum()) if lost.any() else float("nan")
        rows.append({"id": f"test_{index:05d}", "cov": cov, "h0": h0, "h2": h2})
    summary = {
        key: float(np.nanmean([row[key] for row in rows])) for key in ("cov", "h0", "h2")
    }
    summary["valid_coverage_images"] = int(sum(np.isfinite(row["cov"]) for row in rows))
    summary["images"] = len(rows)
    return rows, summary


def load(path, shape):
    images = np.load(path, allow_pickle=False)["images"]
    if images.shape != shape or images.dtype != np.uint8:
        raise ValueError(f"Unexpected array: {path}, {images.shape}, {images.dtype}")
    return images


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--batch-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    shape = (2296, 128, 128)
    originals = load(args.data_dir / "test_input_path.npz", shape)
    targets = load(args.data_dir / "test_target_path.npz", shape)
    result = {
        "split": "independent_test_frozen_predictions",
        "test_used_for_training_tuning_or_selection": False,
        "analysis": "ink mask threshold sensitivity; median-relative dark-pixel threshold",
        "threshold_offsets": [25, 35, 45],
        "test_input_sha256": sha256(args.data_dir / "test_input_path.npz"),
        "test_target_sha256": sha256(args.data_dir / "test_target_path.npz"),
        "source_group_bootstrap": "not_available: no test source manifest was supplied",
        "runs": [],
    }
    all_rows = []
    for seed in (20261022, 20261023, 20261024):
        for model in ("restormer", "k3"):
            prediction_path = args.batch_dir / "test_frozen" / f"{model}_s{seed}" / "test_predictions.npz"
            predictions = load(prediction_path, shape)
            frozen_summary = json.loads((prediction_path.parent / "summary.json").read_text())
            if sha256(prediction_path) != frozen_summary["prediction_sha256"]:
                raise ValueError(f"Prediction hash mismatch: {prediction_path}")
            run = {"model": model, "seed": seed, "prediction_sha256": frozen_summary["prediction_sha256"], "thresholds": {}}
            for offset in (25, 35, 45):
                rows, summary = summarize(originals, targets, predictions, offset)
                if offset == 35:
                    for key in ("cov", "h0", "h2"):
                        if not math.isclose(summary[key], frozen_summary["summary"][key], rel_tol=0, abs_tol=1e-12):
                            raise AssertionError(f"t=35 mismatch: {model}, {seed}, {key}, {summary[key]}, {frozen_summary['summary'][key]}")
                run["thresholds"][str(offset)] = summary
                for row in rows:
                    all_rows.append({"model": model, "seed": seed, "offset": offset, **row})
                print(json.dumps({"model": model, "seed": seed, "offset": offset, **summary}), flush=True)
            result["runs"].append(run)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "threshold_sensitivity.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (args.output / "per_image.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["model", "seed", "offset", "id", "cov", "h0", "h2"])
        writer.writeheader()
        writer.writerows(all_rows)
    print("THRESHOLD_SENSITIVITY_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
