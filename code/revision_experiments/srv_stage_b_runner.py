# Server-side script: srv_stage_b_runner.py
# Exact 12,000-update protocol trainer + full frozen-test evaluator for Stage B ablations.
import argparse
import csv
import json
import math
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity
from skimage.morphology import skeletonize

sys.path.insert(0, "/root/autodl-tmp/capacity_control_20261128/source/external_runner")
from archs.local_restormer import LocalResidualFeedForward, LocalResidualRestormer
from factory import learning_rate, load_protocol, make_model, make_optimizer, read_images, sha256
from metrics import Ctx, mask
from train import atomic_json, atomic_npz, atomic_torch, batch_order, predict_uint8, validate

DATA_DIR = Path("/root/autodl-tmp/loss_pilot_20261116/data")


def build_stage_b_model(variant: str, seed: int, protocol: dict) -> torch.nn.Module:
    if variant == "restormer":
        return make_model("restormer", seed, protocol)
    if variant == "lr_k3_l1" or variant in ("partial_w025", "grad_weighted", "lr_k3_lambda010"):
        return make_model("local_k3_restormer", seed, protocol)
    base_cfg = dict(protocol["models"]["restormer"]["architecture"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if variant == "pos_e23l16":
        m = LocalResidualRestormer(
            **base_cfg, target_stages=("encoder_level2", "encoder_level3"),
            kernel_size=3, projection_init="zero",
        )
        for i in range(4):
            m.latent[i].ffn = LocalResidualFeedForward(m.latent[i].ffn, kernel_size=3, projection_init="zero")
        return m
    if variant == "pos_e123l24":
        return LocalResidualRestormer(
            **base_cfg,
            target_stages=("encoder_level1", "encoder_level2", "encoder_level3", "latent"),
            kernel_size=3, projection_init="zero",
        )
    if variant == "pos_dec12":
        return LocalResidualRestormer(
            **base_cfg,
            target_stages=("decoder_level3", "decoder_level2"),
            kernel_size=3, projection_init="zero",
        )
    if variant == "pos_encdec32":
        return LocalResidualRestormer(
            **base_cfg,
            target_stages=("encoder_level2", "encoder_level3", "latent", "decoder_level3", "decoder_level2"),
            kernel_size=3, projection_init="zero",
        )
    raise ValueError(f"Unknown variant: {variant}")


def _compute_pair_weights(args):
    inp_u8, tgt_u8 = args
    ctx = Ctx(tgt_u8, inp_u8)
    lost = ctx.lost_sk.astype(np.float32)
    sg = ctx.sg.astype(np.float32)
    # partial w025: 1.0 on M, 0.25 on S(G)\M
    partial = lost + 0.25 * (sg - lost).clip(min=0.0)
    # grad_weighted: weight pixels in S(G) by normalized Sobel gradient magnitude on [0,1] target
    tf = tgt_u8.astype(np.float32) / 255.0
    gx = cv2.Sobel(tf, cv2.CV_32F, 1, 0, ksize=3) / 4.0
    gy = cv2.Sobel(tf, cv2.CV_32F, 0, 1, ksize=3) / 4.0
    gmag = np.sqrt(gx * gx + gy * gy)
    if sg.sum() > 0:
        mean_g = float(gmag[sg > 0].mean())
        w_grad = sg * (gmag / max(mean_g, 1e-6))
    else:
        w_grad = np.zeros_like(sg)
    return partial, w_grad.astype(np.float32)


def precompute_weight_bank(mode: str, n_train: int) -> torch.Tensor:
    cache_dir = Path("/root/autodl-tmp/r1_revision_20261217/weight_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{mode}_{n_train}.pt"
    if cache_file.exists():
        return torch.load(cache_file, map_location="cpu", weights_only=True)
    inp = np.load(DATA_DIR / "train_input_path.npz", allow_pickle=False)["images"][:n_train]
    tgt = np.load(DATA_DIR / "train_target_path.npz", allow_pickle=False)["images"][:n_train]
    t0 = time.perf_counter()
    partials, grads = [], []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for p_arr, g_arr in ex.map(_compute_pair_weights, zip(inp, tgt), chunksize=256):
            partials.append(p_arr)
            grads.append(g_arr)
    t_part = torch.from_numpy(np.stack(partials)[:, None])
    t_grad = torch.from_numpy(np.stack(grads)[:, None])
    torch.save(t_part, cache_dir / f"partial_w025_{n_train}.pt")
    torch.save(t_grad, cache_dir / f"grad_weighted_{n_train}.pt")
    print(f"Precomputed weight banks for {n_train} train pairs in {time.perf_counter()-t0:.1f}s", flush=True)
    return t_part if mode == "partial_w025" else t_grad


def eval_3px_neighborhood(originals: np.ndarray, targets: np.ndarray, preds: np.ndarray):
    kernel = np.ones((7, 7), np.uint8)  # 3-px Chebyshev neighborhood dilation
    precs, recs, f1s, maes = [], [], [], []
    for x, y, p in zip(originals, targets, preds):
        gt_ink = mask(y)
        in_ink = mask(x)
        lost = skeletonize(gt_ink) & ~in_ink
        if not lost.any():
            continue
        reg = cv2.dilate(lost.astype(np.uint8), kernel) > 0
        pr_ink = mask(p)
        gt_r = gt_ink & reg
        pr_r = pr_ink & reg
        tp = int((gt_r & pr_r).sum())
        fp = int((~gt_r & pr_r).sum())
        fn = int((gt_r & ~pr_r).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 0.0 if prec + rec == 0 else (2 * prec * rec / (prec + rec))
        mae = float(np.mean(np.abs(p.astype(np.float64) - y.astype(np.float64))[reg]))
        precs.append(prec * 100.0)
        recs.append(rec * 100.0)
        f1s.append(f1 * 100.0)
        maes.append(mae)
    return {
        "n_valid_3px": len(precs),
        "prec_3px": float(np.mean(precs)),
        "rec_3px": float(np.mean(recs)),
        "f1_3px": float(np.mean(f1s)),
        "mae_3px": float(np.mean(maes)),
    }


def evaluate_frozen_test(variant: str, seed: int, run_dir: Path, protocol: dict):
    test_dir = run_dir / "test"
    sum_path = test_dir / "summary.json"
    if sum_path.exists():
        print(f"[{variant} s={seed}] test summary already exists", flush=True)
        return
    test_dir.mkdir(parents=True, exist_ok=True)
    model = build_stage_b_model(variant, seed, protocol).cuda().eval()
    ckpt = run_dir / "best.pth"
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
    inputs_t = read_images(DATA_DIR, "test_input_path", 2296)
    preds, secs = predict_uint8(model, inputs_t, 8)
    originals = np.load(DATA_DIR / "test_input_path.npz", allow_pickle=False)["images"]
    targets = np.load(DATA_DIR / "test_target_path.npz", allow_pickle=False)["images"]
    atomic_npz(test_dir / "test_predictions.npz", preds)

    rows = []
    keys = ["psnr", "ssim", "cov", "h0", "h2", "m0", "m2", "cldice", "iou"]
    for i, (orig, tgt, pr) in enumerate(zip(originals, targets, preds)):
        ctx = Ctx(tgt, orig)
        m = ctx.full(pr)
        m["ssim"] = float(structural_similarity(tgt, pr, data_range=255))
        pm = mask(pr)
        m["iou"] = float((ctx.gt & pm).sum() / max(int((ctx.gt | pm).sum()), 1))
        rows.append({"id": f"test_{i:05d}", **m})

    with (test_dir / "per_image.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", *keys])
        w.writeheader()
        w.writerows(rows)

    summary = {k: float(np.nanmean([r[k] for r in rows])) for k in keys}
    summary.update(eval_3px_neighborhood(originals, targets, preds))
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    meta = {
        "variant": variant, "seed": seed, "parameters": sum(p.numel() for p in model.parameters()),
        "best_val_step": status["best_step"], "best_val_psnr": status["best_psnr"],
        "inference_seconds": secs, "summary": summary,
    }
    atomic_json(sum_path, meta)
    print(f"[{variant} s={seed}] TEST PSNR={summary['psnr']:.4f} SSIM={summary['ssim']:.4f} C={summary['cov']*100:.3f}% F1_3px={summary['f1_3px']:.3f}% Prec_3px={summary['prec_3px']:.3f}% Rec_3px={summary['rec_3px']:.3f}%", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=(
        "restormer", "lr_k3_l1", "pos_e23l16", "pos_e123l24",
        "pos_dec12", "pos_encdec32", "partial_w025", "grad_weighted"
    ))
    ap.add_argument("--seed", type=int, default=20261022)
    ap.add_argument("--microbatch", type=int, default=8)
    ap.add_argument("--lambda-c", type=float, default=0.10)
    ap.add_argument("--out-root", type=Path, default=Path("/root/autodl-tmp/r1_revision_20261217/stage_b_runs"))
    args = ap.parse_args()

    run_dir = args.out_root / f"{args.variant}_s{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    status_path = run_dir / "status.json"
    protocol = load_protocol()

    if status_path.exists() and json.loads(status_path.read_text(encoding="utf-8")).get("complete"):
        print(f"[{args.variant} s={args.seed}] training already complete", flush=True)
        evaluate_frozen_test(args.variant, args.seed, run_dir, protocol)
        return

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    arch_key = "restormer" if args.variant == "restormer" else "local_k3_restormer"
    last_path = run_dir / "last.pth"
    ckpt = torch.load(last_path, map_location="cpu", weights_only=True) if last_path.exists() else None
    started_step = int(ckpt["step"]) if ckpt is not None else 0

    random.seed(args.seed)
    np_rng = np.random.default_rng(args.seed)
    model = build_stage_b_model(args.variant, args.seed, protocol).cuda()
    opt = make_optimizer(model, arch_key, protocol)
    history = []
    if ckpt is not None:
        model.load_state_dict(ckpt["model"], strict=True)
        opt.load_state_dict(ckpt["optimizer"])
        history = ckpt["history"]
        random.setstate(ckpt["python_rng"])
        np_rng.bit_generator.state = ckpt["numpy_rng"]
        torch.set_rng_state(ckpt["torch_rng"])
        torch.cuda.set_rng_state_all(ckpt["cuda_rng"])

    n_train = protocol["data"]["train_count"]
    inputs = read_images(DATA_DIR, "train_input_path", n_train)
    targets = read_images(DATA_DIR, "train_target_path", n_train)
    val_inputs = read_images(DATA_DIR, "val_input_path", protocol["data"]["validation_count"])
    val_targets = read_images(DATA_DIR, "val_target_path", protocol["data"]["validation_count"])

    use_aux = args.variant in ("partial_w025", "grad_weighted")
    weight_bank = precompute_weight_bank(args.variant, n_train).cuda() if use_aux else None

    total_updates = 12000
    epoch_steps = math.ceil(n_train / 16)
    order = batch_order(args.seed, started_step // epoch_steps, n_train)
    best_psnr = max((h["val_psnr"] for h in history), default=-math.inf)
    best_step = max(history, key=lambda h: h["val_psnr"])["step"] if history else None

    t0 = time.perf_counter()
    for step in range(started_step + 1, total_updates + 1):
        model.train()
        pos = ((step - 1) % epoch_steps) * 16
        if step > 1 and pos == 0:
            order = batch_order(args.seed, (step - 1) // epoch_steps, n_train)
        batch_idx = order[pos:pos + 16]
        lr = learning_rate(arch_key, step, protocol)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        for micro in batch_idx.split(args.microbatch):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(inputs[micro]).float()
                l1 = F.l1_loss(pred, targets[micro])
                if use_aux:
                    w = weight_bank[micro]
                    err = (pred - targets[micro]).abs()
                    aux = ((err * w).sum(dim=(1, 2, 3)) / w.sum(dim=(1, 2, 3)).clamp_min(1e-6)).mean()
                    loss = l1 + args.lambda_c * aux
                else:
                    loss = l1
            (loss * (len(micro) / len(batch_idx))).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 100:
            dt100 = time.perf_counter() - t0
            print(f"[{args.variant} s={args.seed}] step=100 elapsed={dt100:.1f}s (est total={dt100*120/60:.1f} min)", flush=True)

        if step % 1000 == 0:
            vpsnr, _, _ = validate(model, val_inputs, val_targets, 8)
            history.append({"step": step, "val_psnr": vpsnr, "elapsed_s": time.perf_counter() - t0})
            atomic_json(run_dir / "history.json", history)
            if vpsnr > best_psnr:
                best_psnr = vpsnr
                best_step = step
                atomic_torch(run_dir / "best.pth", model.state_dict())
            atomic_torch(last_path, {
                "step": step, "arch": arch_key, "seed": args.seed,
                "model": model.state_dict(), "optimizer": opt.state_dict(),
                "history": history, "python_rng": random.getstate(),
                "numpy_rng": np_rng.bit_generator.state,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
            })
            print(f"[{args.variant} s={args.seed}] step={step}/12000 val_psnr={vpsnr:.4f} best={best_psnr:.4f}@{best_step} ({time.perf_counter()-t0:.0f}s)", flush=True)

    atomic_json(status_path, {
        "complete": True, "variant": args.variant, "seed": args.seed, "step": total_updates,
        "best_step": best_step, "best_psnr": best_psnr, "total_seconds": time.perf_counter() - t0,
        "parameters": sum(p.numel() for p in model.parameters()),
    })
    del inputs, targets, weight_bank
    torch.cuda.empty_cache()
    evaluate_frozen_test(args.variant, args.seed, run_dir, protocol)


if __name__ == "__main__":
    main()
