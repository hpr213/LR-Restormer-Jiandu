# Server-side script: exp_r1_2_early_divergence.py
# Tracks step 0..1000 feature divergence for Restormer vs LR-Restormer (identity init vs default init).
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/root/autodl-tmp/capacity_control_20261128/source/external_runner")
from archs.local_restormer import LocalResidualFeedForward, LocalResidualRestormer
from factory import learning_rate, load_protocol, make_model, make_optimizer, read_images
from train import batch_order, validate

DATA_DIR = Path("/root/autodl-tmp/loss_pilot_20261116/data")
OUT_PATH = Path("/root/autodl-tmp/r1_revision_20261217/r1_2_early_divergence.json")
SEED = 20261022
STEPS_TRACK = [0, 25, 50, 100, 200, 300, 500, 750, 1000]
VAL_PSNR_STEPS = {0, 200, 500, 1000}


def build_variant(name: str, protocol: dict) -> torch.nn.Module:
    if name == "restormer":
        return make_model("restormer", SEED, protocol).cuda()
    if name == "lr_identity_init":
        return make_model("local_k3_restormer", SEED, protocol).cuda()
    if name == "lr_default_init":
        cfg = dict(protocol["models"]["local_k3_restormer"]["architecture"])
        cfg["projection_init"] = "default"
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        return LocalResidualRestormer(**cfg).cuda()
    raise ValueError(name)


@torch.inference_mode()
def capture_features(model: torch.nn.Module, val_sub: torch.Tensor) -> dict[str, torch.Tensor]:
    model.eval()
    feats = {k: [] for k in ("encoder_level2", "encoder_level3", "latent", "output")}
    hooks = []
    for name in ("encoder_level2", "encoder_level3", "latent"):
        mod = getattr(model, name)
        def _mk(key):
            def _hook(_m, _inp, out):
                feats[key].append(out.detach().float().cpu())
            return _hook
        hooks.append(mod.register_forward_hook(_mk(name)))
    try:
        for chunk in val_sub.split(16):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(chunk).float().clamp(0, 1)
            feats["output"].append(out.detach().cpu())
    finally:
        for h in hooks:
            h.remove()
    return {k: torch.cat(v, dim=0) for k, v in feats.items()}


@torch.inference_mode()
def measure_branch_stats(model: torch.nn.Module, val_sub: torch.Tensor) -> dict:
    if not isinstance(model, LocalResidualRestormer):
        return {}
    model.eval()
    delta_w_norms = []
    local_w_norms = []
    for stage_name in model.local_target_stages:
        for blk in getattr(model, stage_name):
            ffn = blk.ffn
            if isinstance(ffn, LocalResidualFeedForward):
                delta_w_norms.append(float(ffn.delta.weight.detach().float().norm().item()))
                local_w_norms.append(float(ffn.local.weight.detach().float().norm().item()))
    # Hook latent LR-GDFN branches on first 64 val images
    ratios = []
    hooks = []
    for stage_name in model.local_target_stages:
        for blk in getattr(model, stage_name):
            ffn = blk.ffn
            cache = {}
            def _h_dw(_m, _inp, out, c=cache):
                c["dw"] = out.detach().float()
            def _h_delta(_m, _inp, out, c=cache):
                if "dw" in c:
                    num = out.detach().float().flatten(1).norm(dim=1)
                    den = c["dw"].flatten(1).norm(dim=1).clamp_min(1e-8)
                    ratios.append(float((num / den).mean().item()))
            hooks.append(ffn.dwconv.register_forward_hook(_h_dw))
            hooks.append(ffn.delta.register_forward_hook(_h_delta))
    try:
        for chunk in val_sub[:64].split(16):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _ = model(chunk)
    finally:
        for h in hooks:
            h.remove()
    return {
        "mean_delta_weight_fro": float(np.mean(delta_w_norms)),
        "mean_local_weight_fro": float(np.mean(local_w_norms)),
        "mean_branch_l2_ratio": float(np.mean(ratios)) if ratios else 0.0,
    }


def compare_features(f_mod: dict, f_base: dict) -> dict:
    out = {}
    for k in f_base:
        a = f_mod[k].flatten(1)
        b = f_base[k].flatten(1)
        cos = float(F.cosine_similarity(a, b, dim=1).mean().item())
        rel_l2 = float(((a - b).norm(dim=1) / b.norm(dim=1).clamp_min(1e-8)).mean().item())
        max_abs = float((a - b).abs().max().item())
        out[k] = {"cos_sim": cos, "rel_l2_diff": rel_l2, "max_abs_diff": max_abs}
    return out


def run_trajectory(name: str, protocol: dict, inputs, targets, val_inputs, val_targets):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(SEED)
    np.random.default_rng(SEED)
    model = build_variant(name, protocol)
    opt = make_optimizer(model, "local_k3_restormer" if name != "restormer" else "restormer", protocol)
    val_sub = val_inputs[:256]
    snapshots = {}
    epoch_steps = math.ceil(len(inputs) / 16)
    order = batch_order(SEED, 0, len(inputs))

    # Step 0
    snapshots[0] = {
        "feats": capture_features(model, val_sub),
        "branch": measure_branch_stats(model, val_sub),
        "val_psnr": validate(model, val_inputs, val_targets, 8)[0],
    }

    for step in range(1, 1001):
        model.train()
        pos = ((step - 1) % epoch_steps) * 16
        if step > 1 and pos == 0:
            order = batch_order(SEED, (step - 1) // epoch_steps, len(inputs))
        batch_idx = order[pos:pos + 16]
        lr = learning_rate("local_k3_restormer" if name != "restormer" else "restormer", step, protocol)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        for micro in batch_idx.split(8):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(inputs[micro]).float()
                loss = F.l1_loss(pred, targets[micro])
            (loss * (len(micro) / len(batch_idx))).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step in STEPS_TRACK:
            vpsnr = validate(model, val_inputs, val_targets, 8)[0] if step in VAL_PSNR_STEPS else None
            snapshots[step] = {
                "feats": capture_features(model, val_sub),
                "branch": measure_branch_stats(model, val_sub),
                "val_psnr": vpsnr,
            }
            print(f"[{name}] step={step} val_psnr={vpsnr} branch={snapshots[step]['branch']}", flush=True)
    return snapshots


def main():
    t0 = time.perf_counter()
    protocol = load_protocol()
    inputs = read_images(DATA_DIR, "train_input_path", protocol["data"]["train_count"])
    targets = read_images(DATA_DIR, "train_target_path", protocol["data"]["train_count"])
    val_inputs = read_images(DATA_DIR, "val_input_path", protocol["data"]["validation_count"])
    val_targets = read_images(DATA_DIR, "val_target_path", protocol["data"]["validation_count"])

    snaps = {}
    for name in ("restormer", "lr_identity_init", "lr_default_init"):
        snaps[name] = run_trajectory(name, protocol, inputs, targets, val_inputs, val_targets)

    # Compute pairwise divergence vs restormer at same step (and self-drift from step 0)
    records = []
    for step in STEPS_TRACK:
        base_f = snaps["restormer"][step]["feats"]
        rec = {
            "step": step,
            "restormer_val_psnr": snaps["restormer"][step]["val_psnr"],
        }
        for name in ("lr_identity_init", "lr_default_init"):
            rec[name] = {
                "vs_restormer_same_step": compare_features(snaps[name][step]["feats"], base_f),
                "branch": snaps[name][step]["branch"],
                "val_psnr": snaps[name][step]["val_psnr"],
            }
        records.append(rec)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps({
        "seed": SEED,
        "steps": STEPS_TRACK,
        "elapsed_seconds": time.perf_counter() - t0,
        "records": records,
    }, indent=2), encoding="utf-8")
    print(f"R1_2_DONE in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
