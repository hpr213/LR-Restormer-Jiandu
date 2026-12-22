"""Compare baseline, local control and WFR at the local control's raw H0."""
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
    parser.add_argument("--baseline-predictions", required=True, type=Path)
    parser.add_argument("--local-predictions", required=True, type=Path)
    parser.add_argument("--wfr-predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    inputs = np.load(args.data_dir / "val_input_path.npz", allow_pickle=False)["images"]
    targets = np.load(args.data_dir / "val_target_path.npz", allow_pickle=False)["images"]
    paths = {"baseline": args.baseline_predictions, "local": args.local_predictions, "wfr": args.wfr_predictions}
    predictions = {name: np.load(path, allow_pickle=False)["images"] for name, path in paths.items()}
    if any(array.shape != (2464, 128, 128) or array.dtype != np.uint8 for array in predictions.values()):
        raise ValueError("all predictions must be uint8 validation arrays")
    ctxs = [Ctx(target, original) for target, original in zip(targets, inputs)]
    raw = {name: summarize(ctxs, array) for name, array in predictions.items()}
    target_h0 = raw["local"]["h0"]
    result = {
        "split": "validation_only", "target_h0": target_h0,
        "independent_test_used": False,
        "prediction_sha256": {name: sha256(path) for name, path in paths.items()},
        "raw": raw, "aligned": {},
    }
    for name, array in predictions.items():
        transform = match_on_validation(ctxs, array, lambda ctx, pred: ctx.h0(pred), target_h0)
        aligned = np.stack([
            apply_blend(array[i], transform["family"], transform["a"], transform["b"], transform["w"])
            for i in range(len(array))
        ]).astype(np.uint8)
        result["aligned"][name] = {"transform": transform, "metrics": summarize(ctxs, aligned)}
        print(json.dumps({"aligned": name, "result": result["aligned"][name]}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
