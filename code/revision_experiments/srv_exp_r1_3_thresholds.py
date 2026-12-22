# Server-side script: exp_r1_3_thresholds.py
# Evaluates 6 saved 3-seed configurations across 13 binarization thresholds t in [20..50].
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from skimage.morphology import skeletonize

OFFSETS = [20, 22, 25, 28, 30, 32, 35, 38, 40, 42, 45, 48, 50]
DATA_DIR = Path("/root/autodl-tmp/loss_pilot_20261116/data")
OUT_PATH = Path("/root/autodl-tmp/r1_revision_20261217/r1_3_thresholds.json")

CONFIGS = {
    "Projection-only (L1)": [
        f"/root/autodl-tmp/capacity_control_20261128/runs_l1/seed_{s}/test/test_predictions.npz"
        for s in (20261022, 20261023, 20261024)
    ],
    "LR-Restormer (lambda=0.02)": [
        f"/root/autodl-tmp/lr_weight_rerun_20261130/lambda_0.02/seed_{s}/test/test_predictions.npz"
        for s in (20261022, 20261023, 20261024)
    ],
    "LR-Restormer (lambda=0.05)": [
        f"/root/autodl-tmp/lr_weight_rerun_20261130/lambda_0.05/seed_{s}/test/test_predictions.npz"
        for s in (20261022, 20261023, 20261024)
    ],
    "LR-Restormer (lambda=0.10)": [
        f"/root/autodl-tmp/lambda010_recheck_20261128/seed_{s}/test/test_predictions.npz"
        for s in (20261022, 20261023, 20261024)
    ],
    "Full-skeleton (lambda=0.10)": [
        f"/root/autodl-tmp/structure_loss_controls_20261203/runs/full_skeleton/seed_{s}/test/test_predictions.npz"
        for s in (20261022, 20261023, 20261024)
    ],
    "soft-clDice (lambda=0.10)": [
        f"/root/autodl-tmp/structure_loss_controls_20261203/runs/soft_cldice/seed_{s}/test/test_predictions.npz"
        for s in (20261022, 20261023, 20261024)
    ],
}

_G = {}

def _init_worker(inp_bytes, tgt_bytes, shape):
    _G["inp"] = np.frombuffer(inp_bytes, dtype=np.uint8).reshape(shape)
    _G["tgt"] = np.frombuffer(tgt_bytes, dtype=np.uint8).reshape(shape)
    # Precompute median & lost_skeleton per threshold
    inp = _G["inp"]
    tgt = _G["tgt"]
    inp_med = np.median(inp, axis=(1, 2))
    tgt_med = np.median(tgt, axis=(1, 2))
    _G["lost"] = {}
    for t in OFFSETS:
        tm = tgt < (tgt_med[:, None, None] - t)
        im = inp < (inp_med[:, None, None] - t)
        lost_list = []
        den_list = []
        valid_idx = []
        for i in range(shape[0]):
            sg = skeletonize(tm[i])
            lost = sg & ~im[i]
            s = int(lost.sum())
            if s > 0:
                valid_idx.append(i)
                lost_list.append(lost)
                den_list.append(s)
        _G["lost"][t] = (valid_idx, lost_list, np.array(den_list, dtype=np.float64))

def _eval_pred_file(npz_path: str):
    arr = np.load(npz_path, allow_pickle=False)["images"]
    pred_med = np.median(arr, axis=(1, 2))
    res = {}
    for t in OFFSETS:
        pm = arr < (pred_med[:, None, None] - t)
        valid_idx, lost_list, dens = _G["lost"][t]
        covs = []
        for idx, lost, den in zip(valid_idx, lost_list, dens):
            covs.append(float((pm[idx] & lost).sum()) / den)
        res[t] = {"mean": float(np.mean(covs) * 100.0), "n_valid": len(valid_idx)}
    return npz_path, res

def main():
    inp = np.load(DATA_DIR / "test_input_path.npz", allow_pickle=False)["images"]
    tgt = np.load(DATA_DIR / "test_target_path.npz", allow_pickle=False)["images"]
    all_paths = [p for paths in CONFIGS.values() for p in paths]
    with ProcessPoolExecutor(
        max_workers=8,
        initializer=_init_worker,
        initargs=(inp.tobytes(), tgt.tobytes(), inp.shape),
    ) as ex:
        per_file = dict(ex.map(_eval_pred_file, all_paths))

    summary = {}
    for name, paths in CONFIGS.items():
        by_t = {}
        for t in OFFSETS:
            vals = [per_file[p][t]["mean"] for p in paths]
            n_val = per_file[paths[0]][t]["n_valid"]
            by_t[str(t)] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)),
                "seeds": vals,
                "n_valid": n_val,
            }
        # linear slope across t
        ts = np.array(OFFSETS, dtype=np.float64)
        ms = np.array([by_t[str(t)]["mean"] for t in OFFSETS])
        slope = float(np.polyfit(ts, ms, 1)[0])
        summary[name] = {"thresholds": by_t, "slope_pp_per_gray": slope}

    # Check rank ordering consistency across all 6 configs at every threshold
    rankings = {}
    for t in OFFSETS:
        ranked = sorted(CONFIGS.keys(), key=lambda k: summary[k]["thresholds"][str(t)]["mean"], reverse=True)
        rankings[str(t)] = ranked
    base_rank = rankings[str(35)]
    rank_preserved_all6 = all(r == base_rank for r in rankings.values())
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps({
        "offsets": OFFSETS,
        "configs": summary,
        "rankings": rankings,
        "rank_order_identical_across_all_13_thresholds": rank_preserved_all6,
    }, indent=2), encoding="utf-8")
    print("R1_3_DONE rank_identical:", rank_preserved_all6, "order_t35:", base_rank, flush=True)

if __name__ == "__main__":
    main()
