"""Freeze bidirectional equal-H0 transforms on validation, then evaluate on test."""
import argparse
import json
from pathlib import Path

import numpy as np

from factory import sha256
from metrics import Ctx, apply_blend, match_on_validation


def summarize(contexts, predictions):
    keys = ("cov", "h0", "m0", "h2", "m2", "cldice", "psnr")
    rows = [context.full(prediction) for context, prediction in zip(contexts, predictions)]
    result = {key: float(np.nanmean([row[key] for row in rows])) for key in keys}
    result["valid_coverage_images"] = int(sum(np.isfinite(row["cov"]) for row in rows))
    result["images"] = len(rows)
    return result


def load(path, shape):
    images = np.load(path, allow_pickle=False)["images"]
    if images.shape != shape or images.dtype != np.uint8:
        raise ValueError(f"Unexpected predictions: {path}")
    return images


def transform(images, parameters):
    return np.stack([
        apply_blend(image, parameters["family"], parameters["a"], parameters["b"], parameters["w"])
        for image in images
    ]).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = args.root / f"core_restormer_joint_s{args.seed}_cosine1000"
    candidate = args.root / f"core_local_k3_restormer_joint_s{args.seed}_cosine1000"
    val_inputs = load(args.data_dir / "val_input_path.npz", (2464, 128, 128))
    val_targets = load(args.data_dir / "val_target_path.npz", val_inputs.shape)
    test_inputs = load(args.data_dir / "test_input_path.npz", (2296, 128, 128))
    test_targets = load(args.data_dir / "test_target_path.npz", test_inputs.shape)
    val_paths = {"baseline": baseline / "best_val_predictions.npz", "candidate": candidate / "best_val_predictions.npz"}
    test_paths = {"baseline": baseline / "test" / "test_predictions.npz", "candidate": candidate / "test" / "test_predictions.npz"}
    val_predictions = {key: load(path, val_inputs.shape) for key, path in val_paths.items()}
    test_predictions = {key: load(path, test_inputs.shape) for key, path in test_paths.items()}
    val_contexts = [Ctx(target, original) for target, original in zip(val_targets, val_inputs)]
    test_contexts = [Ctx(target, original) for target, original in zip(test_targets, test_inputs)]
    val_raw = {key: summarize(val_contexts, value) for key, value in val_predictions.items()}
    test_raw = {key: summarize(test_contexts, value) for key, value in test_predictions.items()}
    validation = {
        "split": "validation_alignment_only", "seed": args.seed,
        "independent_test_used_for_alignment": False, "raw": val_raw,
        "prediction_sha256": {key: sha256(path) for key, path in val_paths.items()},
    }
    test = {
        "split": "independent_test_frozen_validation_transform", "seed": args.seed,
        "test_used_for_transform_selection_or_tuning": False, "raw": test_raw,
        "prediction_sha256": {key: sha256(path) for key, path in test_paths.items()},
        "test_input_sha256": sha256(args.data_dir / "test_input_path.npz"),
        "test_target_sha256": sha256(args.data_dir / "test_target_path.npz"),
    }
    for source, target, label in (
        ("baseline", "candidate", "baseline_aligned_to_candidate_h0"),
        ("candidate", "baseline", "candidate_aligned_to_baseline_h0"),
    ):
        parameters = match_on_validation(
            val_contexts, val_predictions[source], lambda context, prediction: context.h0(prediction), val_raw[target]["h0"])
        val_aligned = transform(val_predictions[source], parameters)
        test_aligned = transform(test_predictions[source], parameters)
        validation[label] = {"transform": parameters, "metrics": summarize(val_contexts, val_aligned)}
        test[label] = {"transform": parameters, "metrics": summarize(test_contexts, test_aligned)}
        print(json.dumps({"seed": args.seed, "direction": label, "transform": parameters}), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "validation_alignment.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    (args.output / "test_equal_error.json").write_text(json.dumps(test, indent=2), encoding="utf-8")
    print(json.dumps(test), flush=True)


if __name__ == "__main__":
    main()
