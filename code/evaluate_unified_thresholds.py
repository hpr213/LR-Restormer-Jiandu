"""Fixed threshold-offset sensitivity (25, 35, 45) for a frozen final model."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from skimage.morphology import skeletonize

from factory import sha256


def ink(image, offset):
    return image < np.median(image) - offset


def summarize(inputs, targets, predictions, offset):
    rows = []
    for original, target, prediction in zip(inputs, targets, predictions):
        gt = ink(target, offset)
        inp = ink(original, offset)
        pred = ink(prediction, offset)
        skeleton = skeletonize(gt)
        lost = skeleton & ~inp
        den = max(int(gt.sum()), 1)
        gd = cv2.dilate(gt.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        pd = cv2.dilate(pred.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        rows.append({
            "cov": float((pred & lost).sum() / lost.sum()) if lost.any() else float("nan"),
            "h0": float((pred & ~gt).sum() / den),
            "m0": float((gt & ~pred).sum() / den),
            "h2": float((pred & ~gd).sum() / den),
            "m2": float((gt & ~pd).sum() / den),
        })
    result = {key: float(np.nanmean([row[key] for row in rows])) for key in rows[0]}
    result["valid_coverage_images"] = int(sum(np.isfinite(row["cov"]) for row in rows))
    result["images"] = len(rows)
    return result


def load(path, shape):
    images = np.load(path, allow_pickle=False)["images"]
    assert images.shape == shape and images.dtype == np.uint8
    return images


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    val_inputs = load(args.data_dir / "val_input_path.npz", (2464, 128, 128))
    val_targets = load(args.data_dir / "val_target_path.npz", (2464, 128, 128))
    test_inputs = load(args.data_dir / "test_input_path.npz", (2296, 128, 128))
    test_targets = load(args.data_dir / "test_target_path.npz", (2296, 128, 128))
    val_predictions = load(args.run_dir / "best_val_predictions.npz", val_inputs.shape)
    test_predictions = load(args.run_dir / "test" / "test_predictions.npz", test_inputs.shape)
    result = {
        "label": args.run_dir.name,
        "offsets": [25, 35, 45],
        "offsets_fixed_before_test_evaluation": True,
        "test_used_for_threshold_selection": False,
        "validation": {},
        "independent_test": {},
        "prediction_sha256": {
            "validation": sha256(args.run_dir / "best_val_predictions.npz"),
            "independent_test": sha256(args.run_dir / "test" / "test_predictions.npz"),
        },
    }
    for offset in (25, 35, 45):
        result["validation"][str(offset)] = summarize(val_inputs, val_targets, val_predictions, offset)
        result["independent_test"][str(offset)] = summarize(test_inputs, test_targets, test_predictions, offset)
    for split, path in (("validation", args.run_dir / "validation" / "summary.json"), ("independent_test", args.run_dir / "test" / "summary.json")):
        reference = json.loads(path.read_text())["summary"]
        for key in ("cov", "h0", "h2"):
            if not np.isclose(result[split]["35"][key], reference[key], rtol=0, atol=1e-12):
                raise AssertionError((split, key, result[split]["35"][key], reference[key]))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "threshold_sensitivity.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
