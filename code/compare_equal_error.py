"""Two-way equal-H0 validation comparison using the frozen transform matcher."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from factory import sha256
from metrics import Ctx, apply_blend, match_on_validation


def summarize(ctxs: list[Ctx], predictions: np.ndarray) -> dict[str, float]:
    keys = ("cov", "h0", "m0", "h2", "m2", "cldice", "psnr")
    rows = [ctx.full(pred) for ctx, pred in zip(ctxs, predictions)]
    return {key: float(np.nanmean([row[key] for row in rows])) for key in keys}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--baseline-predictions", required=True, type=Path)
    parser.add_argument("--candidate-predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    inputs = np.load(args.data_dir / "val_input_path.npz", allow_pickle=False)["images"]
    targets = np.load(args.data_dir / "val_target_path.npz", allow_pickle=False)["images"]
    baseline = np.load(args.baseline_predictions, allow_pickle=False)["images"]
    candidate = np.load(args.candidate_predictions, allow_pickle=False)["images"]
    if inputs.shape == targets.shape == baseline.shape == candidate.shape == (2464, 128, 128):
        pass
    else:
        raise ValueError("unexpected validation array shape")
    if baseline.dtype != np.uint8 or candidate.dtype != np.uint8:
        raise TypeError("predictions must be uint8")
    ctxs = [Ctx(target, original) for target, original in zip(targets, inputs)]
    raw_baseline = summarize(ctxs, baseline)
    raw_candidate = summarize(ctxs, candidate)

    def align(source: np.ndarray, target_h0: float) -> tuple[dict, dict]:
        transform = match_on_validation(ctxs, source, lambda ctx, pred: ctx.h0(pred), target_h0)
        aligned = np.stack([
            apply_blend(source[i], transform["family"], transform["a"], transform["b"], transform["w"])
            for i in range(len(source))
        ]).astype(np.uint8)
        return transform, summarize(ctxs, aligned)

    baseline_to_candidate_transform, baseline_to_candidate = align(baseline, raw_candidate["h0"])
    candidate_to_baseline_transform, candidate_to_baseline = align(candidate, raw_baseline["h0"])
    result = {
        "split": "validation_only",
        "images": len(inputs),
        "independent_test_used": False,
        "baseline_predictions_sha256": sha256(args.baseline_predictions),
        "candidate_predictions_sha256": sha256(args.candidate_predictions),
        "raw": {"baseline": raw_baseline, "candidate": raw_candidate},
        "baseline_aligned_to_candidate_h0": {
            "transform": baseline_to_candidate_transform, "metrics": baseline_to_candidate,
        },
        "candidate_aligned_to_baseline_h0": {
            "transform": candidate_to_baseline_transform, "metrics": candidate_to_baseline,
        },
        "note": "Two-way frozen contrast/morph matching on validation predictions; not independent-test evidence.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
