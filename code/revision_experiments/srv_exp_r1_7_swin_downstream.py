# Server-side script: srv_exp_r1_7_swin_downstream.py
# Trains frozen Swin-Tiny downstream evaluators under two hyperparameter settings
# on the source-isolated split (4725 train / 590 val slips, 1972 classes) and
# evaluates synthetic test (N=2240 seen-class) and authentic queries (N=514).
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import Swin_T_Weights, swin_t

sys.path.insert(0, "/root/autodl-tmp/capacity_control_20261128/source/external_runner")
from factory import load_protocol, make_model

BASE = Path("/root/autodl-tmp/r1_revision_20261217")
DS = BASE / "downstream"
MAN = DS / "manifests"
PROC = DS / "processed"
OUT = BASE / "downstream_runs"
DATA_DIR = Path("/root/autodl-tmp/loss_pilot_20261116/data")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def read_jsonl(p: Path):
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


class CharDataset(Dataset):
    def __init__(self, rows, label_map):
        self.rows = rows
        self.label_map = label_map

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        img = cv2.imread(str(PROC / r["image_path"]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(r["image_path"])
        img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_CUBIC)
        x = np.repeat((img.astype(np.float32) / 255.0)[None, ...], 3, axis=0)
        x = (x - MEAN) / STD
        return torch.from_numpy(x), self.label_map.get(r["label"], -1)


class ArrayDataset(Dataset):
    def __init__(self, arr: np.ndarray):
        self.arr = arr

    def __len__(self):
        return len(self.arr)

    def __getitem__(self, idx):
        img = cv2.resize(self.arr[idx], (224, 224), interpolation=cv2.INTER_CUBIC)
        x = np.repeat((img.astype(np.float32) / 255.0)[None, ...], 3, axis=0)
        x = (x - MEAN) / STD
        return torch.from_numpy(x)


def seed_all(seed=20261022):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_swin(cfg_name: str, lr: float, wd: float, ls: float, epochs: int,
               train_rows, val_rows, label_map):
    run_dir = OUT / cfg_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt = run_dir / "best.pth"
    meta_p = run_dir / "training.json"
    if ckpt.exists() and meta_p.exists():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if meta.get("complete"):
            print(f"[{cfg_name}] already trained, best_val_top1={meta['best_val_top1']:.4f}", flush=True)
            return ckpt, meta

    seed_all(20261022)
    dev = torch.device("cuda")
    model = swin_t(weights=Swin_T_Weights.DEFAULT)
    model.head = nn.Linear(model.head.in_features, len(label_map))
    model = model.to(dev)

    tr_dl = DataLoader(CharDataset(train_rows, label_map), batch_size=64, shuffle=True,
                       num_workers=6, pin_memory=True, drop_last=True, persistent_workers=True)
    va_dl = DataLoader(CharDataset(val_rows, label_map), batch_size=128, shuffle=False,
                       num_workers=4, pin_memory=True, persistent_workers=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(tr_dl))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=ls)

    best_acc = -1.0
    best_ep = 0
    history = []
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for x, y in tr_dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += float(loss.detach())

        model.eval()
        correct = 0
        total = 0
        with torch.inference_mode():
            for x, y in va_dl:
                x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x)
                correct += int((logits.argmax(dim=1) == y).sum().item())
                total += len(y)
        acc = correct / total * 100.0
        history.append({"epoch": ep, "loss": loss_sum / len(tr_dl), "val_top1": acc})
        print(f"[{cfg_name}] ep={ep}/{epochs} loss={history[-1]['loss']:.4f} val_top1={acc:.2f}%", flush=True)
        if acc > best_acc:
            best_acc = acc
            best_ep = ep
            torch.save(model.state_dict(), ckpt)

    meta = {
        "complete": True, "cfg_name": cfg_name, "lr": lr, "weight_decay": wd,
        "label_smoothing": ls, "epochs": epochs, "best_epoch": best_ep,
        "best_val_top1": best_acc, "seconds": time.perf_counter() - t0, "history": history,
    }
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ckpt, meta


def load_swin_eval(ckpt: Path, num_classes: int):
    model = swin_t(weights=None)
    model.head = nn.Linear(model.head.in_features, num_classes)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
    head = model.head
    model.head = nn.Identity()
    return model.cuda().eval(), head.cuda().eval()


@torch.inference_mode()
def encode_images(feat_net, head, arr: np.ndarray):
    dl = DataLoader(ArrayDataset(arr), batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
    embs, top5s = [], []
    for x in dl:
        x = x.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            feat = feat_net(x).float()
            logits = head(feat)
        embs.append(torch.nn.functional.normalize(feat, dim=1).cpu().numpy())
        top5s.append(logits.topk(5, dim=1).indices.cpu().numpy())
    return np.concatenate(embs, axis=0), np.concatenate(top5s, axis=0)


def compute_metrics(q_emb: np.ndarray, q_top5: np.ndarray, q_labels: np.ndarray,
                    gal_emb: np.ndarray, gal_labels: np.ndarray, seen_mask: np.ndarray | None = None):
    if seen_mask is not None:
        q_emb = q_emb[seen_mask]
        q_top5 = q_top5[seen_mask]
        q_labels = q_labels[seen_mask]

    # Classification (Top-1 / Top-5 using label indices >= 0)
    valid_cls = q_labels >= 0
    if valid_cls.any():
        t1 = float((q_top5[valid_cls, 0] == q_labels[valid_cls]).mean() * 100.0)
        t5 = float((q_top5[valid_cls] == q_labels[valid_cls, None]).any(axis=1).mean() * 100.0)
    else:
        t1, t5 = float("nan"), float("nan")

    # Retrieval against gallery (supports unseen class labels by comparing string labels!)
    sims = q_emb @ gal_emb.T  # (Q, G)
    order = np.argsort(-sims, axis=1)
    r1_hits = []
    r5_hits = []
    aps = []
    for i in range(len(q_labels)):
        rel = (gal_labels[order[i]] == q_labels[i])
        r1_hits.append(float(rel[0]))
        r5_hits.append(float(rel[:5].any()))
        n_pos = int(rel.sum())
        if n_pos > 0:
            ranks = np.nonzero(rel)[0] + 1
            precisions = np.arange(1, n_pos + 1, dtype=np.float64) / ranks
            aps.append(float(precisions.mean()))
    return {
        "n": int(len(q_labels)),
        "top1": t1,
        "top5": t5,
        "r1": float(np.mean(r1_hits) * 100.0),
        "r5": float(np.mean(r5_hits) * 100.0),
        "map": float(np.mean(aps) * 100.0) if aps else float("nan"),
    }


@torch.inference_mode()
def infer_real(arch: str, ckpt_path: Path, real_inp: np.ndarray, seed: int, protocol: dict) -> np.ndarray:
    cache_path = OUT / "real_cache" / f"{arch}_{seed}_{ckpt_path.parent.name}_{ckpt_path.parent.parent.name}.npz"
    if cache_path.exists():
        return np.load(cache_path, allow_pickle=False)["images"]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    m = make_model(arch, seed, protocol).cuda().eval()
    m.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True), strict=True)
    preds = []
    x_all = torch.from_numpy(real_inp).float().div_(255.0)[:, None].cuda()
    for chunk in x_all.split(16):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = m(chunk).float().clamp_(0, 1)
        preds.append(y.mul(255).round().byte()[:, 0].cpu())
    arr = torch.cat(preds, dim=0).numpy()
    np.savez_compressed(cache_path, images=arr)
    del m
    torch.cuda.empty_cache()
    return arr


def main():
    train_rows = read_jsonl(MAN / "encoder_train.jsonl")
    val_rows = read_jsonl(MAN / "encoder_val.jsonl")
    gal_rows = read_jsonl(MAN / "gallery.jsonl")
    test_rows = read_jsonl(MAN / "test.jsonl")
    real_rows = read_jsonl(MAN / "real_test.jsonl")

    # Strict source isolation assertions
    tr_s = {r["source_image"] for r in train_rows}
    va_s = {r["source_image"] for r in val_rows}
    ga_s = {r["source_image"] for r in gal_rows}
    te_s = {r["source_image"] for r in test_rows}
    re_s = {r["source_image"] for r in real_rows}
    assert not (tr_s & va_s), "train vs val source overlap!"
    assert not ((tr_s | va_s | ga_s) & (te_s | re_s)), "train/val/gallery vs test/real overlap!"
    print(f"Verified splits: train_slips={len(tr_s)}, val_slips={len(va_s)}, gal_slips={len(ga_s)}, test_slips={len(te_s)}, real_slips={len(re_s)}", flush=True)

    labels = sorted({r["label"] for r in train_rows})
    label_map = {v: i for i, v in enumerate(labels)}

    # Train two Swin-Tiny hyperparameter configs
    ckpts = {}
    ckpts["swin_std"] = train_swin("swin_std", 3e-4, 0.05, 0.1, 15, train_rows, val_rows, label_map)
    ckpts["swin_alt"] = train_swin("swin_alt", 1e-4, 0.01, 0.0, 15, train_rows, val_rows, label_map)

    # Load gallery images + labels
    gal_imgs = np.stack([cv2.imread(str(PROC / r["image_path"]), cv2.IMREAD_GRAYSCALE) for r in gal_rows])
    gal_str_labels = np.array([r["label"] for r in gal_rows])
    test_str_labels = np.array([r["label"] for r in test_rows])
    test_idx_labels = np.array([label_map.get(r["label"], -1) for r in test_rows])
    seen_mask = test_idx_labels >= 0
    real_str_labels = np.array([r["label"] for r in real_rows])
    real_idx_labels = np.array([label_map.get(r["label"], -1) for r in real_rows])
    print(f"Synthetic seen={int(seen_mask.sum())}/{len(seen_mask)}; Real seen={int((real_idx_labels>=0).sum())}/{len(real_idx_labels)}", flush=True)

    # Gather arrays to evaluate
    protocol = load_protocol()
    synth_inp = np.load(DATA_DIR / "test_input_path.npz", allow_pickle=False)["images"]
    synth_tgt = np.load(DATA_DIR / "test_target_path.npz", allow_pickle=False)["images"]
    real_inp = np.load(DS / "real/real_input.npz", allow_pickle=False)["images"]
    real_rest = np.load(DS / "real/restormer.npz", allow_pickle=False)["images"]

    seeds = (20261022, 20261023, 20261024)
    synth_methods = {
        "Degraded input": [synth_inp],
        "Projection-only (L1)": [np.load(f"/root/autodl-tmp/capacity_control_20261128/runs_l1/seed_{s}/test/test_predictions.npz")["images"] for s in seeds],
        "Full-skeleton (0.10)": [np.load(f"/root/autodl-tmp/structure_loss_controls_20261203/runs/full_skeleton/seed_{s}/test/test_predictions.npz")["images"] for s in seeds],
        "soft-clDice (0.10)": [np.load(f"/root/autodl-tmp/structure_loss_controls_20261203/runs/soft_cldice/seed_{s}/test/test_predictions.npz")["images"] for s in seeds],
        "LR-Restormer (0.02)": [np.load(f"/root/autodl-tmp/lr_weight_rerun_20261130/lambda_0.02/seed_{s}/test/test_predictions.npz")["images"] for s in seeds],
        "LR-Restormer (0.05)": [np.load(f"/root/autodl-tmp/lr_weight_rerun_20261130/lambda_0.05/seed_{s}/test/test_predictions.npz")["images"] for s in seeds],
        "LR-Restormer (0.10)": [np.load(f"/root/autodl-tmp/lambda010_recheck_20261128/seed_{s}/test/test_predictions.npz")["images"] for s in seeds],
        "Clean target (ceiling)": [synth_tgt],
    }
    real_methods = {
        "Raw query input": [real_inp],
        "Restormer (L1, seed22)": [real_rest],
        "Projection-only (L1)": [infer_real("projection_only_restormer", Path(f"/root/autodl-tmp/capacity_control_20261128/runs_l1/seed_{s}/best.pth"), real_inp, s, protocol) for s in seeds],
        "Full-skeleton (0.10)": [infer_real("local_k3_restormer", Path(f"/root/autodl-tmp/structure_loss_controls_20261203/runs/full_skeleton/seed_{s}/best.pth"), real_inp, s, protocol) for s in seeds],
        "soft-clDice (0.10)": [infer_real("local_k3_restormer", Path(f"/root/autodl-tmp/structure_loss_controls_20261203/runs/soft_cldice/seed_{s}/best.pth"), real_inp, s, protocol) for s in seeds],
        "LR-Restormer (0.02)": [infer_real("local_k3_restormer", Path(f"/root/autodl-tmp/lr_weight_rerun_20261130/lambda_0.02/seed_{s}/best.pth"), real_inp, s, protocol) for s in seeds],
        "LR-Restormer (0.05)": [infer_real("local_k3_restormer", Path(f"/root/autodl-tmp/lr_weight_rerun_20261130/lambda_0.05/seed_{s}/best.pth"), real_inp, s, protocol) for s in seeds],
        "LR-Restormer (0.10)": [infer_real("local_k3_restormer", Path(f"/root/autodl-tmp/lambda010_recheck_20261128/seed_{s}/best.pth"), real_inp, s, protocol) for s in seeds],
    }

    # Include any newly trained Stage B models if present later
    results = {}
    for cfg_name, (ckpt, meta) in ckpts.items():
        feat_net, head = load_swin_eval(ckpt, len(labels))
        gal_emb, _ = encode_images(feat_net, head, gal_imgs)

        def _agg(method_dict, q_idx_labels, q_str_labels, mask=None):
            out_m = {}
            for mname, arrs in method_dict.items():
                seed_res = []
                for arr in arrs:
                    q_emb, q_top5 = encode_images(feat_net, head, arr)
                    # Class accuracy uses index labels; retrieval mAP/R@1 uses string labels against gallery string labels!
                    sims = (q_emb[mask] if mask is not None else q_emb) @ gal_emb.T
                    sub_top5 = q_top5[mask] if mask is not None else q_top5
                    sub_idx = q_idx_labels[mask] if mask is not None else q_idx_labels
                    sub_str = q_str_labels[mask] if mask is not None else q_str_labels
                    valid_cls = sub_idx >= 0
                    top1 = float((sub_top5[valid_cls, 0] == sub_idx[valid_cls]).mean() * 100.0) if valid_cls.any() else float("nan")
                    top5 = float((sub_top5[valid_cls] == sub_idx[valid_cls, None]).any(axis=1).mean() * 100.0) if valid_cls.any() else float("nan")
                    order = np.argsort(-sims, axis=1)
                    r1_hits, r5_hits, aps = [], [], []
                    for i in range(len(sub_str)):
                        rel = (gal_str_labels[order[i]] == sub_str[i])
                        r1_hits.append(float(rel[0]))
                        r5_hits.append(float(rel[:5].any()))
                        npos = int(rel.sum())
                        if npos > 0:
                            ranks = np.nonzero(rel)[0] + 1
                            aps.append(float((np.arange(1, npos + 1, dtype=np.float64) / ranks).mean()))
                    seed_res.append({
                        "top1": top1, "top5": top5,
                        "r1": float(np.mean(r1_hits) * 100.0),
                        "r5": float(np.mean(r5_hits) * 100.0),
                        "map": float(np.mean(aps) * 100.0) if aps else float("nan"),
                    })
                agg = {}
                for k in ("top1", "top5", "r1", "r5", "map"):
                    vals = [r[k] for r in seed_res]
                    agg[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, "seeds": vals}
                out_m[mname] = agg
            return out_m

        results[cfg_name] = {
            "meta": meta,
            "synthetic": _agg(synth_methods, test_idx_labels, test_str_labels, seen_mask),
            "real": _agg(real_methods, real_idx_labels, real_str_labels, None),
        }
        del feat_net, head
        torch.cuda.empty_cache()

    out_json = BASE / "r1_7_swin_downstream.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("R1_7_DONE", flush=True)


if __name__ == "__main__":
    main()
