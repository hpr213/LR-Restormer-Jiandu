# Server-side script: exp_r2_6_profile.py
# Profiles params, batch=1/batch=8 RTX 5090 latency, and TRUE isolated peak VRAM across configurations.
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/root/autodl-tmp/capacity_control_20261128/source/external_runner")
from archs.local_restormer import LocalResidualFeedForward, LocalResidualRestormer
from factory import load_protocol, make_model

OUT_PATH = Path("/root/autodl-tmp/r1_revision_20261217/r2_6_profile.json")


def make_custom_l16(protocol):
    cfg = dict(protocol["models"]["local_k3_restormer"]["architecture"])
    cfg["target_stages"] = ["encoder_level2", "encoder_level3"]
    m = LocalResidualRestormer(**cfg)
    for i in range(4):
        m.latent[i].ffn = LocalResidualFeedForward(m.latent[i].ffn, kernel_size=3, projection_init="zero")
    return m


def profile_builder(name: str, builder):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = builder().cuda().eval()
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    results = {"params_m": round(params_m, 4)}
    for bs, warmup, iters in [(1, 20, 120), (8, 10, 40)]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        x = torch.randn(bs, 1, 128, 128, device="cuda", dtype=torch.float32)
        with torch.inference_mode():
            for _ in range(warmup):
                _ = model(x)
            torch.cuda.synchronize()
            times_ms = []
            for _ in range(iters):
                t0 = time.perf_counter()
                _ = model(x)
                torch.cuda.synchronize()
                times_ms.append((time.perf_counter() - t0) * 1000.0)
        peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
        q25, q50, q75 = np.percentile(times_ms, [25, 50, 75])
        results[f"batch_{bs}"] = {
            "median_ms_per_batch": float(q50),
            "median_ms_per_img": float(q50 / bs),
            "q25_ms_per_img": float(q25 / bs),
            "q75_ms_per_img": float(q75 / bs),
            "peak_vram_mib": float(peak_mib),
        }
        del x
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return results


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    protocol = load_protocol()
    base_cfg = protocol["models"]["restormer"]["architecture"]
    builders = [
        ("Restormer (base, 0 blk)", lambda: make_model("restormer", 20261022, protocol)),
        ("Projection-only (20 blk)", lambda: make_model("projection_only_restormer", 20261022, protocol)),
        ("LR E2 only (k=3, 6 blk)", lambda: LocalResidualRestormer(**base_cfg, target_stages=("encoder_level2",), kernel_size=3, projection_init="zero")),
        ("LR E2+E3 (k=3, 12 blk)", lambda: LocalResidualRestormer(**base_cfg, target_stages=("encoder_level2", "encoder_level3"), kernel_size=3, projection_init="zero")),
        ("LR E2+E3+L4 (k=3, 16 blk)", lambda: make_custom_l16(protocol)),
        ("LR-Restormer E2+E3+L (k=3, 20 blk)", lambda: make_model("local_k3_restormer", 20261022, protocol)),
        ("LR E1+E2+E3+L (k=3, 24 blk)", lambda: LocalResidualRestormer(**base_cfg, target_stages=("encoder_level1", "encoder_level2", "encoder_level3", "latent"), kernel_size=3, projection_init="zero")),
        ("LR D3+D2 (k=3, 12 blk)", lambda: LocalResidualRestormer(**base_cfg, target_stages=("decoder_level3", "decoder_level2"), kernel_size=3, projection_init="zero")),
        ("LR E2+E3+L+D3+D2 (k=3, 32 blk)", lambda: LocalResidualRestormer(**base_cfg, target_stages=("encoder_level2", "encoder_level3", "latent", "decoder_level3", "decoder_level2"), kernel_size=3, projection_init="zero")),
    ]
    out = {}
    for name, fn in builders:
        out[name] = profile_builder(name, fn)
        print(name, out[name]["params_m"], "M | b1:", round(out[name]["batch_1"]["median_ms_per_img"], 2), "ms | b1_vram:", round(out[name]["batch_1"]["peak_vram_mib"], 1), "MiB | b8:", round(out[name]["batch_8"]["median_ms_per_img"], 2), "ms/img | b8_vram:", round(out[name]["batch_8"]["peak_vram_mib"], 1), "MiB", flush=True)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("R2_6_ISOLATED_DONE", flush=True)


if __name__ == "__main__":
    main()
