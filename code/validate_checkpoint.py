"""Validate an existing last/best checkpoint without changing its training run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from factory import load_protocol, make_model, read_images
from train import atomic_npz, predict_uint8


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--validation-batch", type=int, default=8)
    args = parser.parse_args()
    protocol = load_protocol()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if "step" not in checkpoint or checkpoint["arch"] != args.arch or checkpoint["seed"] != args.seed:
        raise ValueError("checkpoint identity mismatch")
    model = make_model(args.arch, args.seed, protocol).cuda()
    model.load_state_dict(checkpoint["model"], strict=True)
    inputs = read_images(args.data_dir, "val_input_path", protocol["data"]["validation_count"])
    predictions, seconds = predict_uint8(model, inputs, args.validation_batch)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_npz(args.output, predictions)
    metadata = {
        "arch": args.arch, "seed": args.seed, "step": int(checkpoint["step"]),
        "images": len(predictions), "dtype": str(predictions.dtype),
        "validation_seconds": seconds, "independent_test_used": False,
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
