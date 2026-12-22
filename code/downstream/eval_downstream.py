import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import convnext_tiny, resnet50

OUT = Path("/root/autodl-tmp/downstream_recognition_1206")
DATA = OUT / "data"
EVAL_DIR = OUT / "evaluators"
RES_DIR = OUT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

SYN_DATA = Path("/root/autodl-tmp/loss_pilot_20261116/data")
SEEDS = (20261022, 20261023, 20261024)
ARMS = ("pix2pix", "rest000", "rest010", "lr000_replay", "lr010")
METRICS = ("cls_top1", "cls_top5", "ret_r1", "ret_r5", "ret_map")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
BATCH = 128


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def preprocess_eval(imgs_u8: np.ndarray, device: torch.device, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    x = torch.from_numpy(imgs_u8.copy()).to(device).float().div_(255.0).unsqueeze(1)
    x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False).clamp_(0.0, 1.0)
    x = x.repeat(1, 3, 1, 1)
    return (x - mean) / std


class FrozenEvaluator:
    def __init__(self, arch: str, num_classes: int, device: torch.device):
        self.arch = arch
        self.device = device
        self.mean = torch.tensor(IMAGENET_MEAN, device=device)[None, :, None, None]
        self.std = torch.tensor(IMAGENET_STD, device=device)[None, :, None, None]
        report = json.loads((EVAL_DIR / arch / "training.json").read_text(encoding="utf-8"))
        assert report.get("complete"), f"{arch} not complete"
        if arch == "convnext_tiny":
            m = convnext_tiny(weights=None)
            m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
        elif arch == "resnet50":
            m = resnet50(weights=None)
            m.fc = nn.Linear(m.fc.in_features, num_classes)
        else:
            raise ValueError(arch)
        m.load_state_dict(torch.load(EVAL_DIR / arch / "best.pth", map_location="cpu", weights_only=True), strict=True)
        self.model = m.eval().to(device)

    @torch.no_grad()
    def extract(self, imgs_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        embs = []
        logits_all = []
        for s in range(0, len(imgs_u8), BATCH):
            xb = preprocess_eval(imgs_u8[s : s + BATCH], self.device, self.mean, self.std)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if self.arch == "convnext_tiny":
                    feat = self.model.features(xb)
                    feat = self.model.avgpool(feat)
                    emb = self.model.classifier[:2](feat)
                    lg = self.model.classifier[2](emb)
                else:
                    x = self.model.conv1(xb)
                    x = self.model.bn1(x)
                    x = self.model.relu(x)
                    x = self.model.maxpool(x)
                    x = self.model.layer1(x)
                    x = self.model.layer2(x)
                    x = self.model.layer3(x)
                    x = self.model.layer4(x)
                    x = self.model.avgpool(x)
                    emb = torch.flatten(x, 1)
                    lg = self.model.fc(emb)
            embs.append(F.normalize(emb.float(), dim=1).cpu().numpy())
            logits_all.append(lg.float().cpu().numpy())
        return np.concatenate(embs, axis=0), np.concatenate(logits_all, axis=0)


def compute_per_query_metrics(
    q_embs: np.ndarray,
    q_logits: np.ndarray,
    q_y: np.ndarray,
    gal_embs: np.ndarray,
    gal_y: np.ndarray,
) -> dict[str, np.ndarray]:
    n = len(q_y)
    pred1 = q_logits.argmax(axis=1)
    top5_cls = np.argpartition(-q_logits, 4, axis=1)[:, :5]
    cls_top1 = (pred1 == q_y).astype(np.float64)
    cls_top5 = (top5_cls == q_y[:, None]).any(axis=1).astype(np.float64)

    ret_r1 = np.zeros(n, dtype=np.float64)
    ret_r5 = np.zeros(n, dtype=np.float64)
    ret_map = np.zeros(n, dtype=np.float64)

    for s in range(0, n, 256):
        e = min(n, s + 256)
        sims = q_embs[s:e] @ gal_embs.T
        order = np.argsort(-sims, axis=1)
        for j in range(e - s):
            yi = q_y[s + j]
            ranked_labels = gal_y[order[j]]
            rel = (ranked_labels == yi)
            ret_r1[s + j] = float(rel[0])
            ret_r5[s + j] = float(rel[:5].any())
            pos_idx = np.flatnonzero(rel)
            if len(pos_idx) > 0:
                prec_at_k = np.arange(1, len(pos_idx) + 1, dtype=np.float64) / (pos_idx + 1.0)
                ret_map[s + j] = float(prec_at_k.mean())
            else:
                ret_map[s + j] = 0.0

    return {
        "cls_top1": cls_top1,
        "cls_top5": cls_top5,
        "ret_r1": ret_r1,
        "ret_r5": ret_r5,
        "ret_map": ret_map,
    }


def load_syn_predictions(arm: str, seed: int) -> np.ndarray:
    base = Path("/root/autodl-tmp")
    if arm == "lr010":
        p = base / f"lambda010_recheck_20261128/seed_{seed}/test/test_predictions.npz"
    else:
        p = base / f"factorial_1204/{arm}/seed_{seed}/test/test_predictions.npz"
    arr = np.load(p, allow_pickle=False)["images"]
    assert arr.shape == (2296, 128, 128) and arr.dtype == np.uint8
    return arr


def load_real_predictions(arm: str, seed: int) -> np.ndarray:
    p = OUT / f"real_preds/{arm}/seed_{seed}/real_predictions.npz"
    arr = np.load(p, allow_pickle=False)["images"]
    assert arr.shape == (514, 128, 128) and arr.dtype == np.uint8
    return arr


def cluster_bootstrap(diffs_per_seed: np.ndarray, sources: list[str], n_boot: int = 5000, seed: int = 20261206) -> tuple[float, float, float]:
    """diffs_per_seed: (n_seeds, n_queries). Cluster by unique source bamboo slip."""
    q_mean = diffs_per_seed.mean(axis=0)
    by_src = defaultdict(list)
    for val, s in zip(q_mean, sources):
        by_src[s].append(float(val))
    src_means = np.array([np.mean(v) for v in by_src.values()], dtype=np.float64)
    obs = float(src_means.mean())
    rng = np.random.default_rng(seed)
    k = len(src_means)
    idx = rng.integers(0, k, size=(n_boot, k))
    boots = src_means[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return obs, float(lo), float(hi)


def main() -> None:
    device = torch.device("cuda:0")
    labels = json.loads((DATA / "labels.json").read_text(encoding="utf-8"))
    num_classes = len(labels)

    tr = np.load(DATA / "encoder_train_images.npz", allow_pickle=False)
    gal_idx = np.load(DATA / "gallery_indices.npy", allow_pickle=False)
    gal_imgs = tr["images"][gal_idx]
    gal_y = tr["y"][gal_idx].astype(np.int64)
    del tr

    real_meta = json.loads((DATA / "real_meta.json").read_text(encoding="utf-8"))
    real_y = np.array([r["y"] for r in real_meta], dtype=np.int64)
    real_sources = [r["source_image"] for r in real_meta]
    real_qual = np.array([r["quality"] for r in real_meta], dtype=np.float64)
    real_inp = np.load(DATA / "real_input.npz", allow_pickle=False)["images"]

    test_meta_obj = json.loads((DATA / "test_meta.json").read_text(encoding="utf-8"))
    syn_rows = test_meta_obj["rows"]
    seen_mask = np.array([r["y"] >= 0 for r in syn_rows], dtype=bool)
    syn_y = np.array([r["y"] for r in syn_rows], dtype=np.int64)[seen_mask]
    syn_sources = [r["source_image"] for r in syn_rows if r["y"] >= 0]
    syn_inp = np.load(SYN_DATA / "test_input_path.npz", allow_pickle=False)["images"][seen_mask]
    syn_tgt = np.load(SYN_DATA / "test_target_path.npz", allow_pickle=False)["images"][seen_mask]
    print(f"Gallery={len(gal_y)}, Real queries={len(real_y)}, Synthetic seen queries={len(syn_y)}", flush=True)

    # Quality strata for real queries
    ranked_q = sorted(range(len(real_meta)), key=lambda i: (real_meta[i]["quality"], real_meta[i]["index"]))
    n_q1 = len(real_meta) // 4 + (1 if len(real_meta) % 4 else 0)  # 129
    n_half = len(real_meta) // 2  # 257
    strata = {
        "all": np.ones(len(real_meta), dtype=bool),
        "q1_lowest": np.isin(np.arange(len(real_meta)), ranked_q[:n_q1]),
        "low_half": np.isin(np.arange(len(real_meta)), ranked_q[:n_half]),
        "high_half": np.isin(np.arange(len(real_meta)), ranked_q[n_half:]),
    }

    per_seed_syn = []
    summary_syn = []
    per_seed_real = []
    summary_real = []
    quartile_rows = []
    contrast_rows = []

    raw_store = {}  # (evaluator, domain, arm) -> list[dict_of_arrays] across seeds

    for ev_name in ("convnext_tiny", "resnet50"):
        ev = FrozenEvaluator(ev_name, num_classes, device)
        gal_embs, _ = ev.extract(gal_imgs)

        # Synthetic input & oracle target
        for static_arm, arr in (("input", syn_inp), ("target", syn_tgt)):
            embs, lgs = ev.extract(arr)
            res = compute_per_query_metrics(embs, lgs, syn_y, gal_embs, gal_y)
            raw_store[(ev_name, "synthetic", static_arm)] = [res]
            row = {"evaluator": ev_name, "arm": static_arm, "seed": 0, "n": len(syn_y)}
            for m in METRICS:
                v = float(res[m].mean())
                row[m] = v
                summary_syn.append({"evaluator": ev_name, "arm": static_arm, "metric": m, "mean": v, "sample_sd": 0.0, "seed22": v, "seed23": v, "seed24": v})
            per_seed_syn.append(row)

        # Real input
        embs, lgs = ev.extract(real_inp)
        res_ri = compute_per_query_metrics(embs, lgs, real_y, gal_embs, gal_y)
        raw_store[(ev_name, "real", "input")] = [res_ri]
        row = {"evaluator": ev_name, "arm": "input", "seed": 0, "n": len(real_y)}
        for m in METRICS:
            v = float(res_ri[m].mean())
            row[m] = v
            summary_real.append({"evaluator": ev_name, "arm": "input", "metric": m, "mean": v, "sample_sd": 0.0, "seed22": v, "seed23": v, "seed24": v})
        per_seed_real.append(row)
        for st_name, st_mask in strata.items():
            qrow = {"evaluator": ev_name, "stratum": st_name, "arm": "input", "n": int(st_mask.sum())}
            for m in METRICS:
                qrow[m] = float(res_ri[m][st_mask].mean())
                qrow[m + "_sd"] = 0.0
            quartile_rows.append(qrow)

        # 5 restoration arms x 3 seeds
        for arm in ARMS:
            syn_list = []
            real_list = []
            for seed in SEEDS:
                s_arr = load_syn_predictions(arm, seed)[seen_mask]
                embs, lgs = ev.extract(s_arr)
                s_res = compute_per_query_metrics(embs, lgs, syn_y, gal_embs, gal_y)
                syn_list.append(s_res)
                s_row = {"evaluator": ev_name, "arm": arm, "seed": seed, "n": len(syn_y)}
                for m in METRICS:
                    s_row[m] = float(s_res[m].mean())
                per_seed_syn.append(s_row)

                r_arr = load_real_predictions(arm, seed)
                embs_r, lgs_r = ev.extract(r_arr)
                r_res = compute_per_query_metrics(embs_r, lgs_r, real_y, gal_embs, gal_y)
                real_list.append(r_res)
                r_row = {"evaluator": ev_name, "arm": arm, "seed": seed, "n": len(real_y)}
                for m in METRICS:
                    r_row[m] = float(r_res[m].mean())
                per_seed_real.append(r_row)

            raw_store[(ev_name, "synthetic", arm)] = syn_list
            raw_store[(ev_name, "real", arm)] = real_list

            for domain, d_list, sum_out in (("synthetic", syn_list, summary_syn), ("real", real_list, summary_real)):
                for m in METRICS:
                    vals = [float(x[m].mean()) for x in d_list]
                    sum_out.append(
                        {
                            "evaluator": ev_name,
                            "arm": arm,
                            "metric": m,
                            "mean": st.mean(vals),
                            "sample_sd": st.stdev(vals),
                            "seed22": vals[0],
                            "seed23": vals[1],
                            "seed24": vals[2],
                        }
                    )

            for st_name, st_mask in strata.items():
                qrow = {"evaluator": ev_name, "stratum": st_name, "arm": arm, "n": int(st_mask.sum())}
                for m in METRICS:
                    vals = [float(x[m][st_mask].mean()) for x in real_list]
                    qrow[m] = st.mean(vals)
                    qrow[m + "_sd"] = st.stdev(vals)
                quartile_rows.append(qrow)

        # Paired contrasts with source-clustered Bootstrap 95% CI
        pairs = [
            ("lr010_vs_input", "lr010", "input"),
            ("lr010_vs_pix2pix", "lr010", "pix2pix"),
            ("lr010_vs_rest010", "lr010", "rest010"),
            ("lr010_vs_lr000", "lr010", "lr000_replay"),
            ("rest010_vs_rest000", "rest010", "rest000"),
            ("rest010_vs_input", "rest010", "input"),
            ("pix2pix_vs_input", "pix2pix", "input"),
        ]
        for domain, srcs in (("real", real_sources), ("synthetic", syn_sources)):
            for cname, a_arm, b_arm in pairs:
                a_list = raw_store[(ev_name, domain, a_arm)]
                b_list = raw_store[(ev_name, domain, b_arm)]
                for m in METRICS:
                    if len(b_list) == 1:
                        diffs = np.stack([a_list[i][m] - b_list[0][m] for i in range(3)], axis=0)
                    else:
                        diffs = np.stack([a_list[i][m] - b_list[i][m] for i in range(3)], axis=0)
                    seed_diffs = diffs.mean(axis=1).tolist()
                    obs_src, ci_lo, ci_hi = cluster_bootstrap(diffs, srcs)
                    contrast_rows.append(
                        {
                            "evaluator": ev_name,
                            "domain": domain,
                            "contrast": cname,
                            "metric": m,
                            "query_mean_diff": st.mean(seed_diffs),
                            "seed_sd": st.stdev(seed_diffs),
                            "source_clustered_diff": obs_src,
                            "ci95_low": ci_lo,
                            "ci95_high": ci_hi,
                            "seed22_diff": seed_diffs[0],
                            "seed23_diff": seed_diffs[1],
                            "seed24_diff": seed_diffs[2],
                        }
                    )

        del ev
        torch.cuda.empty_cache()

    write_csv(RES_DIR / "per_seed_synthetic.csv", per_seed_syn)
    write_csv(RES_DIR / "summary_synthetic.csv", summary_syn)
    write_csv(RES_DIR / "per_seed_real.csv", per_seed_real)
    write_csv(RES_DIR / "summary_real.csv", summary_real)
    write_csv(RES_DIR / "real_quartiles.csv", quartile_rows)
    write_csv(RES_DIR / "paired_contrasts.csv", contrast_rows)

    summary_json = {
        "counts": {"gallery": int(len(gal_y)), "real_queries": int(len(real_y)), "synthetic_seen_queries": int(len(syn_y)), "classes": num_classes},
        "summary_real": summary_real,
        "summary_synthetic": summary_synthetic,
        "paired_contrasts": contrast_rows,
        "real_quartiles": quartile_rows,
    }
    (RES_DIR / "summary.json").write_text(json.dumps(summary_json, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DOWNSTREAM_EVALUATION_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
