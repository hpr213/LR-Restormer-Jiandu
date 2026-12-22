import json
import sys
from pathlib import Path

import numpy as np
import torch

BASE = Path("/root/autodl-tmp")
OUT = BASE / "downstream_recognition_1206"
DATA = BASE / "loss_pilot_20261116/data"
sys.path.insert(0, str(DATA.parent / "source/external_runner"))
sys.path.insert(0, str(BASE / "factorial_1204"))

from factory import load_protocol, make_model, sha256  # noqa: E402
from pix import Pix  # noqa: E402
from train import atomic_json, atomic_npz, predict_uint8  # noqa: E402

EXPECTED_REAL_INPUT_SHA256 = "7dba0c44bf9b586f3c15f504c532f1d6a70013a711101ff210ceb3067db64c91"
SEEDS = (20261022, 20261023, 20261024)


def checkpoint_spec(arm: str, seed: int) -> tuple[str, Path]:
    if arm == "pix2pix":
        return "pix2pix", BASE / f"factorial_1204/pix2pix/seed_{seed}/best.pth"
    if arm == "rest000":
        return "restormer", BASE / f"factorial_1204/rest000/seed_{seed}/best.pth"
    if arm == "rest010":
        return "restormer", BASE / f"factorial_1204/rest010/seed_{seed}/best.pth"
    if arm == "lr000_replay":
        return "local_k3_restormer", BASE / f"factorial_1204/lr000_replay/seed_{seed}/best.pth"
    if arm == "lr010":
        return "local_k3_restormer", BASE / f"lambda010_recheck_20261128/seed_{seed}/best.pth"
    raise ValueError(f"Unknown arm: {arm}")


def main() -> None:
    real_npz_path = OUT / "data/real_input.npz"
    real_sha = sha256(real_npz_path)
    if real_sha != EXPECTED_REAL_INPUT_SHA256:
        raise ValueError(f"real_input.npz sha256 mismatch: {real_sha}")
    arr = np.load(real_npz_path, allow_pickle=False)["images"]
    assert arr.shape == (514, 128, 128) and arr.dtype == np.uint8, (arr.shape, arr.dtype)
    inputs = torch.from_numpy(arr.copy()).float().div_(255.0)[:, None].cuda()

    protocol = load_protocol()
    manifest = {"real_input_sha256": real_sha, "images": 514, "arms": {}}
    arms = ("pix2pix", "rest000", "rest010", "lr000_replay", "lr010")

    for arm in arms:
        manifest["arms"][arm] = {}
        for seed in SEEDS:
            arch, ckpt = checkpoint_spec(arm, seed)
            assert ckpt.exists(), f"Missing checkpoint: {ckpt}"
            ckpt_sha = sha256(ckpt)
            out_dir = OUT / f"real_preds/{arm}/seed_{seed}"
            out_dir.mkdir(parents=True, exist_ok=True)
            pred_path = out_dir / "real_predictions.npz"
            summary_path = out_dir / "summary.json"
            if pred_path.exists() and summary_path.exists():
                prev = json.loads(summary_path.read_text(encoding="utf-8"))
                if prev.get("checkpoint_sha256") == ckpt_sha and prev.get("real_input_sha256") == real_sha:
                    print(f"[SKIP] {arm} seed={seed} already done.", flush=True)
                    manifest["arms"][arm][str(seed)] = prev
                    continue

            if arch == "pix2pix":
                model = Pix().cuda().eval()
            else:
                model = make_model(arch, seed, protocol).cuda().eval()
            model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)

            preds, seconds = predict_uint8(model, inputs, 16)
            assert preds.shape == (514, 128, 128) and preds.dtype == np.uint8
            atomic_npz(pred_path, preds)
            pred_sha = sha256(pred_path)
            rec = {
                "arm": arm,
                "arch": arch,
                "seed": seed,
                "images": 514,
                "real_input_sha256": real_sha,
                "checkpoint": str(ckpt),
                "checkpoint_sha256": ckpt_sha,
                "prediction_sha256": pred_sha,
                "inference_seconds": seconds,
            }
            atomic_json(summary_path, rec)
            manifest["arms"][arm][str(seed)] = rec
            print(f"[INFER] {arm} seed={seed} done in {seconds:.2f}s pred_sha={pred_sha[:12]}", flush=True)
            del model
            torch.cuda.empty_cache()

    atomic_json(OUT / "real_preds/manifest.json", manifest)
    print("ALL_15_REAL_INFERENCES_DONE", flush=True)


if __name__ == "__main__":
    main()
