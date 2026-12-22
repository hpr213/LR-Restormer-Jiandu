# Server-side script: srv_exp_r1_6_features.py
# Compares hidden-layer LR-GDFN branch responses vs Projection-only branch responses
# inside the 3-px fracture neighborhood vs background across all 2,294 test glyphs.
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

sys.path.insert(0, "/root/autodl-tmp/capacity_control_20261128/source/external_runner")
from archs.local_restormer import LocalResidualFeedForward
from archs.projection_only_restormer import ProjectionOnlyFeedForward
from factory import load_protocol, make_model, read_images
from metrics import Ctx

DATA_DIR = Path("/root/autodl-tmp/loss_pilot_20261116/data")
OUT_DIR = Path("/root/autodl-tmp/r1_revision_20261217")
STAGES = ("encoder_level2", "encoder_level3", "latent")


def stage_spatial_size(stage: str) -> int:
    return {"encoder_level2": 64, "encoder_level3": 32, "latent": 16}[stage]


@torch.inference_mode()
def analyze_checkpoint(label: str, arch: str, seed: int, ckpt_path: Path,
                       inputs_t: torch.Tensor, test_inp_u8: np.ndarray, test_tgt_u8: np.ndarray,
                       sample_indices: list[int], protocol: dict):
    model = make_model(arch, seed, protocol).cuda().eval()
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True), strict=True)

    # Precompute 3-px missing-skeleton region and Sobel target gradients at full resolution (128x128)
    kernel = np.ones((7, 7), np.uint8)
    frac_masks_128, bg_masks_128, gx_128, gy_128, valid_idx = [], [], [], [], []
    for i, (inp_u8, tgt_u8) in enumerate(zip(test_inp_u8, test_tgt_u8)):
        ctx = Ctx(tgt_u8, inp_u8)
        if not ctx.lost_sk.any():
            continue
        reg = (cv2.dilate(ctx.lost_sk.astype(np.uint8), kernel) > 0).astype(np.float32)
        bg = (~cv2.dilate(ctx.gt.astype(np.uint8), kernel) > 0).astype(np.float32)
        tf = tgt_u8.astype(np.float32) / 255.0
        gx = cv2.Sobel(tf, cv2.CV_32F, 1, 0, ksize=3) / 4.0
        gy = cv2.Sobel(tf, cv2.CV_32F, 0, 1, ksize=3) / 4.0
        valid_idx.append(i)
        frac_masks_128.append(reg)
        bg_masks_128.append(bg)
        gx_128.append(gx)
        gy_128.append(gy)

    frac_t128 = torch.from_numpy(np.stack(frac_masks_128)[:, None]).cuda()  # (N, 1, 128, 128)
    bg_t128 = torch.from_numpy(np.stack(bg_masks_128)[:, None]).cuda()
    gx_t128 = torch.from_numpy(np.stack(gx_128)[:, None]).cuda()
    gy_t128 = torch.from_numpy(np.stack(gy_128)[:, None]).cuda()

    # Hook last block of each stage's delta output (and energy map ||delta(...)||_2 over channels)
    stage_energy = {s: [] for s in STAGES}
    stage_dir_cos = {s: [] for s in STAGES}
    hooks = []
    batch_buf = {}

    for s in STAGES:
        blk = getattr(model, s)[-1]
        ffn = blk.ffn
        assert isinstance(ffn, (LocalResidualFeedForward, ProjectionOnlyFeedForward)), type(ffn)
        def _mk(st=s):
            def _hook(_m, _inp, out):
                batch_buf[st] = out.detach().float()
            return _hook
        hooks.append(ffn.delta.register_forward_hook(_mk()))

    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device="cuda").view(1, 1, 3, 3) / 4.0
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device="cuda").view(1, 1, 3, 3) / 4.0

    valid_tensor = inputs_t[valid_idx]
    sample_maps = {}
    try:
        bs = 64
        for start in range(0, len(valid_idx), bs):
            end = min(start + bs, len(valid_idx))
            batch_buf.clear()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _ = model(valid_tensor[start:end])

            fr_b = frac_t128[start:end]
            bg_b = bg_t128[start:end]
            tgx_b = gx_t128[start:end]
            tgy_b = gy_t128[start:end]

            for s in STAGES:
                delta_feat = batch_buf[s]  # (B, C, H, W)
                # L2 activation energy map across channels
                emap = delta_feat.norm(dim=1, keepdim=True)  # (B, 1, H, W)
                emap_128 = F.interpolate(emap, size=(128, 128), mode="bilinear", align_corners=False)

                e_frac = (emap_128 * fr_b).sum(dim=(1, 2, 3)) / fr_b.sum(dim=(1, 2, 3)).clamp_min(1.0)
                e_bg = (emap_128 * bg_b).sum(dim=(1, 2, 3)) / bg_b.sum(dim=(1, 2, 3)).clamp_min(1.0)
                ratio = (e_frac / e_bg.clamp_min(1e-6)).cpu().numpy()
                stage_energy[s].append(ratio)

                # Directional gradient alignment of upsampled energy map with target Sobel edge vector inside 3-px fracture
                # Note: target ink is dark -> negative gradient points into ink; take |cos| & signed alignment of edge normals
                fgx = F.conv2d(emap_128, sobel_x, padding=1)
                fgy = F.conv2d(emap_128, sobel_y, padding=1)
                # Both normalized vectors at each pixel inside fracture region with strong target edge
                dot = (fgx * tgx_b + fgy * tgy_b).abs()  # orientation axis alignment |cos(theta)| independent of sign polarity
                fnorm = torch.sqrt(fgx * fgx + fgy * fgy).clamp_min(1e-6)
                tnorm = torch.sqrt(tgx_b * tgx_b + tgy_b * tgy_b).clamp_min(1e-6)
                edge_mask = (fr_b > 0.5) & (tnorm > 0.03)
                cos_pix = (dot / (fnorm * tnorm)).clamp(0.0, 1.0)
                c_img = (cos_pix * edge_mask).sum(dim=(1, 2, 3)) / edge_mask.sum(dim=(1, 2, 3)).clamp_min(1.0)
                stage_dir_cos[s].append(c_img.cpu().numpy())

            # Capture visualization maps if any sample_index falls in this chunk
            for k in range(start, end):
                orig_idx = valid_idx[k]
                if orig_idx in sample_indices:
                    e2 = F.interpolate(batch_buf["encoder_level2"][k - start:k - start + 1].norm(dim=1, keepdim=True),
                                       size=(128, 128), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
                    e3 = F.interpolate(batch_buf["encoder_level3"][k - start:k - start + 1].norm(dim=1, keepdim=True),
                                       size=(128, 128), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
                    sample_maps[orig_idx] = {"e2_energy": e2, "e3_energy": e3}
    finally:
        for h in hooks:
            h.remove()
        del model
        torch.cuda.empty_cache()

    res = {}
    for s in STAGES:
        ratios = np.concatenate(stage_energy[s])
        coses = np.concatenate(stage_dir_cos[s])
        res[s] = {
            "frac_to_bg_energy_ratio": ratios,
            "frac_edge_orient_cos": coses,
        }
    return res, sample_maps, valid_idx


def main():
    protocol = load_protocol()
    test_inp_u8 = np.load(DATA_DIR / "test_input_path.npz", allow_pickle=False)["images"]
    test_tgt_u8 = np.load(DATA_DIR / "test_target_path.npz", allow_pickle=False)["images"]
    inputs_t = read_images(DATA_DIR, "test_input_path", 2296)

    # Representative local-loss fracture glyphs from test set
    sample_indices = [88, 765, 1142]
    targets = [
        ("proj_l1_s22", "projection_only_restormer", 20261022,
         Path("/root/autodl-tmp/capacity_control_20261128/runs_l1/seed_20261022/best.pth")),
        ("lr_l1_s22", "local_k3_restormer", 20261022,
         Path("/root/autodl-tmp/r1_revision_20261217/stage_b_runs/lr_k3_l1_s20261022/best.pth")),
        ("lr_010_s22", "local_k3_restormer", 20261022,
         Path("/root/autodl-tmp/lambda010_recheck_20261128/seed_20261022/best.pth")),
        ("lr_010_s23", "local_k3_restormer", 20261023,
         Path("/root/autodl-tmp/lambda010_recheck_20261128/seed_20261023/best.pth")),
        ("lr_010_s24", "local_k3_restormer", 20261024,
         Path("/root/autodl-tmp/lambda010_recheck_20261128/seed_20261024/best.pth")),
        ("proj_l1_s23", "projection_only_restormer", 20261023,
         Path("/root/autodl-tmp/capacity_control_20261128/runs_l1/seed_20261023/best.pth")),
        ("proj_l1_s24", "projection_only_restormer", 20261024,
         Path("/root/autodl-tmp/capacity_control_20261128/runs_l1/seed_20261024/best.pth")),
    ]

    raw_res = {}
    samples_out = {"indices": np.array(sample_indices)}
    for idx in sample_indices:
        samples_out[f"inp_{idx}"] = test_inp_u8[idx]
        samples_out[f"tgt_{idx}"] = test_tgt_u8[idx]

    for lbl, arch, seed, ckpt in targets:
        if not ckpt.exists():
            print(f"SKIP missing {ckpt}", flush=True)
            continue
        r, smap, _ = analyze_checkpoint(lbl, arch, seed, ckpt, inputs_t, test_inp_u8, test_tgt_u8, sample_indices, protocol)
        raw_res[lbl] = r
        for idx, d in smap.items():
            samples_out[f"{lbl}_e2_{idx}"] = d["e2_energy"]
            samples_out[f"{lbl}_e3_{idx}"] = d["e3_energy"]

    summary = {"per_checkpoint": {}, "paired_contrasts": {}}
    for lbl, r in raw_res.items():
        summary["per_checkpoint"][lbl] = {
            s: {
                "mean_frac_bg_ratio": float(np.mean(r[s]["frac_to_bg_energy_ratio"])),
                "median_frac_bg_ratio": float(np.median(r[s]["frac_to_bg_energy_ratio"])),
                "mean_orient_cos": float(np.mean(r[s]["frac_edge_orient_cos"])),
            }
            for s in STAGES
        }

    # Three-seed pooled comparison: LR (0.10) vs Projection-only (L1), plus matched seed 22 LR (L1) vs Proj (L1)
    if "lr_l1_s22" in raw_res and "proj_l1_s22" in raw_res:
        summary["paired_contrasts"]["lr_l1_vs_proj_l1_s22"] = {}
        for s in STAGES:
            for metric in ("frac_to_bg_energy_ratio", "frac_edge_orient_cos"):
                a = raw_res["lr_l1_s22"][s][metric]
                b = raw_res["proj_l1_s22"][s][metric]
                t_stat, p_val = stats.ttest_rel(a, b)
                w_stat, w_p = stats.wilcoxon(a, b)
                summary["paired_contrasts"]["lr_l1_vs_proj_l1_s22"][f"{s}_{metric}"] = {
                    "lr_mean": float(a.mean()), "proj_mean": float(b.mean()),
                    "diff": float((a - b).mean()), "t_stat": float(t_stat),
                    "p_ttest": float(p_val), "p_wilcoxon": float(w_p),
                }

    if all(k in raw_res for k in ("lr_010_s22", "lr_010_s23", "lr_010_s24", "proj_l1_s22", "proj_l1_s23", "proj_l1_s24")):
        summary["paired_contrasts"]["lr_010_vs_proj_l1_3seed"] = {}
        for s in STAGES:
            for metric in ("frac_to_bg_energy_ratio", "frac_edge_orient_cos"):
                a = np.mean([raw_res[f"lr_010_s{x}"][s][metric] for x in (22, 23, 24)], axis=0)
                b = np.mean([raw_res[f"proj_l1_s{x}"][s][metric] for x in (22, 23, 24)], axis=0)
                t_stat, p_val = stats.ttest_rel(a, b)
                w_stat, w_p = stats.wilcoxon(a, b)
                summary["paired_contrasts"]["lr_010_vs_proj_l1_3seed"][f"{s}_{metric}"] = {
                    "lr_mean": float(a.mean()), "proj_mean": float(b.mean()),
                    "diff": float((a - b).mean()), "t_stat": float(t_stat),
                    "p_ttest": float(p_val), "p_wilcoxon": float(w_p),
                }

    (OUT_DIR / "r1_6_features.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savez_compressed(OUT_DIR / "r1_6_feature_samples.npz", **samples_out)
    print("R1_6_FEATURES_DONE", json.dumps(summary["paired_contrasts"], indent=2), flush=True)


if __name__ == "__main__":
    main()
