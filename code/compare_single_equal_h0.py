"""Evaluate one frozen validation prediction array and align it to a fixed H0."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from compare_equal_error import summarize
from factory import sha256
from metrics import Ctx, apply_blend, match_on_validation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--label", required=True)
    parser.add_argument("--target-h0", required=True, type=float)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    inputs = np.load(args.data_dir / "val_input_path.npz", allow_pickle=False)["images"]
    targets = np.load(args.data_dir / "val_target_path.npz", allow_pickle=False)["images"]
    predictions = np.load(args.predictions, allow_pickle=False)["images"]
    if inputs.shape == targets.shape == predictions.shape == (2464, 128, 128):
        pass
    else:
        raise ValueError("unexpected validation array shape")
    if predictions.dtype != np.uint8:
        raise TypeError("predictions must be uint8")

    ctxs = [Ctx(target, original) for target, original in zip(targets, inputs)]
    raw = summarize(ctxs, predictions)
    transform = match_on_validation(
        ctxs, predictions, lambda ctx, pred: ctx.h0(pred), args.target_h0
    )
    aligned = np.stack([
        apply_blend(
            predictions[index], transform["family"], transform["a"],
            transform["b"], transform["w"]
        )
        for index in range(len(predictions))
    ]).astype(np.uint8)
    aligned_metrics = summarize(ctxs, aligned)
    result = {
        "label": args.label,
        "split": "validation_only",
        "images": len(inputs),
        "independent_test_used": False,
        "target_h0": args.target_h0,
        "prediction_sha256": sha256(args.predictions),
        "raw": raw,
        "aligned": {"transform": transform, "metrics": aligned_metrics},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
