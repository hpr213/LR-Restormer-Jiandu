"""Verify the frozen train/validation data contract before model selection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from factory import sha256


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def source_key(value: str) -> str:
    return Path(value.replace("\\", "/")).stem


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.data_dir.resolve()
    train = rows(root / "data" / "revision3" / "train.jsonl")
    validation = rows(root / "data" / "revision3" / "val.jsonl")
    split = json.loads((root / "split.json").read_text(encoding="utf-8"))
    assert len(train) == 19768 and len(validation) == 2464
    assert split["names"] == [row["name"] for row in validation]
    assert len(set(split["names"])) == 2464
    assert set(split["cal"]).isdisjoint(split["held"])
    assert sorted(split["cal"] + split["held"]) == list(range(2464))
    train_sources = {source_key(row["source_image"]) for row in train}
    val_sources = sorted({source_key(row["source_image"]) for row in validation})
    assert train_sources.isdisjoint(val_sources)
    assert split["sources"] == [val_sources.index(source_key(row["source_image"])) for row in validation]
    arrays = {}
    for stem, count in (("train_input_path", 19768), ("train_target_path", 19768),
                         ("val_input_path", 2464), ("val_target_path", 2464)):
        path = root / f"{stem}.npz"
        with path.open("rb") as stream, np.load(stream, allow_pickle=False) as archive:
            assert archive.files == ["images"]
            assert archive["images"].shape == (count, 128, 128)
            assert archive["images"].dtype == np.uint8
        arrays[path.name] = {"sha256": sha256(path), "count": count, "shape": [count, 128, 128]}
    result = {
        "passed": True, "train_pairs": len(train), "validation_pairs": len(validation),
        "train_sources": len(train_sources), "validation_sources": len(val_sources),
        "source_disjoint": True, "validation_names_match_frozen_split": True,
        "calibration_count": len(split["cal"]), "held_count": len(split["held"]),
        "arrays": arrays, "split_sha256": sha256(root / "split.json"),
        "test_arrays_read": False, "real_reference_used_as_target": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
