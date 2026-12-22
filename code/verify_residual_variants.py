"""Initialization, insertion, and update checks for four residual candidates."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch

from archs.residual_variants import ResidualVariantFeedForward
from factory import ROOT, load_protocol, make_model, make_optimizer, sha256


ARCHITECTURES = ("msr_restormer", "car_restormer", "sar_restormer", "scr_restormer")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    protocol = load_protocol()
    seed = protocol["common"]["seeds"][0]
    baseline = make_model("restormer", seed, protocol).cuda().eval()
    original = dict(baseline.named_parameters())
    baseline_parameters = sum(p.numel() for p in baseline.parameters())
    generator = torch.Generator(device="cuda").manual_seed(7201)
    inputs = torch.rand((1, 1, 64, 64), device="cuda", generator=generator)
    target = torch.rand((1, 1, 64, 64), device="cuda", generator=generator)
    with torch.inference_mode():
        reference = baseline(inputs)

    results = []
    for arch in ARCHITECTURES:
        candidate = make_model(arch, seed, protocol).cuda()
        shared = dict(candidate.named_parameters())
        unequal = [name for name, value in original.items()
                   if name not in shared or not torch.equal(value, shared[name])]
        if unequal:
            raise AssertionError(f"{arch} shared parameter mismatch: {unequal[:5]}")
        wrapped = [block for stage in candidate.residual_target_stages
                   for block in getattr(candidate, stage)
                   if isinstance(block.ffn, ResidualVariantFeedForward)]
        if len(wrapped) != 20:
            raise AssertionError((arch, "unexpected insertion count", len(wrapped)))
        candidate.eval()
        with torch.inference_mode():
            before = candidate(inputs)
        difference = float((reference - before).abs().max())
        if difference != 0.0:
            raise AssertionError((arch, "nonzero initial difference", difference))

        optimizer = make_optimizer(candidate, arch, protocol)
        candidate.train()
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.l1_loss(candidate(inputs).float(), target)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            candidate.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        candidate.eval()
        with torch.inference_mode():
            after = candidate(inputs)
        change = float((after - before).abs().max())
        if not torch.isfinite(after).all() or change == 0.0:
            raise AssertionError((arch, "candidate did not update"))
        results.append({
            "arch": arch, "variant": candidate.residual_variant, "passed": True,
            "wrapped_ffn_count": len(wrapped),
            "baseline_parameters": baseline_parameters,
            "candidate_parameters": sum(p.numel() for p in candidate.parameters()),
            "additional_parameters": sum(p.numel() for p in candidate.parameters()) - baseline_parameters,
            "shared_parameters_bitwise_equal": True,
            "initial_output_max_abs_difference": difference,
            "loss": float(loss.detach()), "gradient_norm": float(norm),
            "updated_output_max_abs_difference": change,
        })
        print(json.dumps(results[-1]), flush=True)
        del candidate, optimizer, before, after
        gc.collect()
        torch.cuda.empty_cache()

    output = {
        "passed": True, "seed": seed, "results": results,
        "protocol_sha256": sha256(ROOT / "configs" / "protocol.json"),
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({"all_passed": True, "count": len(results)}), flush=True)


if __name__ == "__main__":
    main()
