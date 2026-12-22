"""Freeze equal-H0 transforms on validation, then only evaluate them on independent test."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from factory import sha256
from metrics import Ctx, apply_blend, match_on_validation


def summarize(ctxs: list[Ctx], predictions: np.ndarray) -> dict[str, float | int]:
    keys = ("cov", "h0", "m0", "h2", "m2", "cldice", "psnr")
    rows = [ctx.full(pred) for ctx, pred in zip(ctxs, predictions)]
    result = {key: float(np.nanmean([row[key] for row in rows])) for key in keys}
    result["valid_coverage_images"] = int(sum(np.isfinite(row["cov"]) for row in rows))
    result["images"] = len(rows)
    return result


def load(path: Path, shape: tuple[int, int, int]) -> np.ndarray:
    images = np.load(path, allow_pickle=False)["images"]
    if images.shape != shape or images.dtype != np.uint8:
        raise ValueError(f"Unexpected predictions: {path}, {images.shape}, {images.dtype}")
    return images


def transform(images: np.ndarray, parameters: dict) -> np.ndarray:
    return np.stack([
        apply_blend(image, parameters["family"], parameters["a"], parameters["b"], parameters["w"])
        for image in images
    ]).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--batch-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    val_inputs = load(args.data_dir / "val_input_path.npz", (2464, 128, 128))
    val_targets = load(args.data_dir / "val_target_path.npz", (2464, 128, 128))
    test_inputs = load(args.data_dir / "test_input_path.npz", (2296, 128, 128))
    test_targets = load(args.data_dir / "test_target_path.npz", (2296, 128, 128))
    k3_parent = "ablation" if args.seed == 20261022 else "confirm_k3"
    val_paths = {
        "baseline": args.batch_dir / "core" / f"restormer_s{args.seed}" / "best_val_predictions.npz",
        "candidate": args.batch_dir / k3_parent / f"local_k3_restormer_s{args.seed}" / "best_val_predictions.npz",
    }
    test_paths = {
        "baseline": args.batch_dir / "test_frozen" / f"restormer_s{args.seed}" / "test_predictions.npz",
        "candidate": args.batch_dir / "test_frozen" / f"k3_s{args.seed}" / "test_predictions.npz",
    }
    val_predictions = {key: load(path, val_inputs.shape) for key, path in val_paths.items()}
    test_predictions = {key: load(path, test_inputs.shape) for key, path in test_paths.items()}
    val_ctxs = [Ctx(target, original) for target, original in zip(val_targets, val_inputs)]
    test_ctxs = [Ctx(target, original) for target, original in zip(test_targets, test_inputs)]
    val_raw = {key: summarize(val_ctxs, value) for key, value in val_predictions.items()}
    test_raw = {key: summarize(test_ctxs, value) for key, value in test_predictions.items()}

    validation = {
        "split": "validation_alignment_only",
        "seed": args.seed,
        "independent_test_used_for_alignment": False,
        "raw": val_raw,
        "prediction_sha256": {key: sha256(path) for key, path in val_paths.items()},
    }
    test = {
        "split": "independent_test_frozen_validation_transform",
        "seed": args.seed,
        "test_used_for_transform_selection_or_tuning": False,
        "raw": test_raw,
        "prediction_sha256": {key: sha256(path) for key, path in test_paths.items()},
        "test_input_sha256": sha256(args.data_dir / "test_input_path.npz"),
        "test_target_sha256": sha256(args.data_dir / "test_target_path.npz"),
        "source_group_bootstrap": "not_available: no test source manifest was supplied",
    }
    for source_key, target_key, label in (
        ("baseline", "candidate", "baseline_aligned_to_candidate_h0"),
        ("candidate", "baseline", "candidate_aligned_to_baseline_h0"),
    ):
        parameters = match_on_validation(
            val_ctxs, val_predictions[source_key], lambda ctx, pred: ctx.h0(pred), val_raw[target_key]["h0"]
        )
        val_aligned = transform(val_predictions[source_key], parameters)
        test_aligned = transform(test_predictions[source_key], parameters)
        validation[label] = {"transform": parameters, "metrics": summarize(val_ctxs, val_aligned)}
        test[label] = {"transform": parameters, "metrics": summarize(test_ctxs, test_aligned)}
        print(json.dumps({"seed": args.seed, "direction": label, "transform": parameters}), flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "validation_alignment.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    (args.output / "test_equal_error.json").write_text(json.dumps(test, indent=2), encoding="utf-8")
    print(json.dumps(test), flush=True)


if __name__ == "__main__":
    main()
