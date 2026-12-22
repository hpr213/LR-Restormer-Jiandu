"""Structural equivalence and gradient checks for the WFR candidate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from archs.wfr_restormer import WFRFeedForward
from archs.wtconv_official import WTConv2d
from factory import load_protocol, make_model, make_optimizer, sha256, ROOT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the server verification")
    protocol = load_protocol()
    seed = protocol["common"]["seeds"][0]

    torch.manual_seed(7101)
    official = WTConv2d(8, 8, kernel_size=5, wt_levels=2, wt_type="db1").cuda()
    sample = torch.randn(2, 8, 17, 19, device="cuda", requires_grad=True)
    wave_output = official(sample)
    if wave_output.shape != sample.shape or not torch.isfinite(wave_output).all():
        raise AssertionError("official WTConv shape or finite-value check failed")
    wave_output.square().mean().backward()
    if sample.grad is None or not torch.isfinite(sample.grad).all():
        raise AssertionError("official WTConv input gradient check failed")
    official_gradients = [p.grad for p in official.parameters() if p.requires_grad]
    if not official_gradients or any(g is None or not torch.isfinite(g).all() for g in official_gradients):
        raise AssertionError("official WTConv parameter gradient check failed")

    baseline = make_model("restormer", seed, protocol).cuda().eval()
    candidate = make_model("wfr_restormer", seed, protocol).cuda().eval()
    baseline_parameters = dict(baseline.named_parameters())
    candidate_parameters = dict(candidate.named_parameters())
    missing = sorted(set(baseline_parameters) - set(candidate_parameters))
    if missing:
        raise AssertionError(f"original parameters missing: {missing[:5]}")
    unequal = [name for name, value in baseline_parameters.items()
               if not torch.equal(value, candidate_parameters[name])]
    if unequal:
        raise AssertionError(f"shared initialization differs: {unequal[:5]}")
    baseline_count = sum(p.numel() for p in baseline.parameters())
    candidate_count = sum(p.numel() for p in candidate.parameters())
    if baseline_count != 26109076:
        raise AssertionError(("unexpected official Restormer parameter count", baseline_count))
    wrapped = [(stage, index) for stage in candidate.wfr_target_stages
               for index, block in enumerate(getattr(candidate, stage))
               if isinstance(block.ffn, WFRFeedForward)]
    if len(wrapped) != 20:
        raise AssertionError(("unexpected WFR insertion count", len(wrapped)))

    generator = torch.Generator(device="cuda").manual_seed(7102)
    inputs = torch.rand((1, 1, 64, 64), device="cuda", generator=generator)
    with torch.inference_mode():
        baseline_output = baseline(inputs)
        candidate_before = candidate(inputs)
    equivalence_max = float((baseline_output - candidate_before).abs().max())
    if equivalence_max != 0.0:
        raise AssertionError(("zero-initialized candidate is not exactly equivalent", equivalence_max))

    candidate.train()
    optimizer = make_optimizer(candidate, "wfr_restormer", protocol)
    target = torch.rand((1, 1, 64, 64), device="cuda", generator=generator)
    optimizer.zero_grad(set_to_none=True)
    loss = torch.nn.functional.l1_loss(candidate(inputs).float(), target)
    loss.backward()
    delta_grads = [block.ffn.delta.weight.grad for stage in candidate.wfr_target_stages
                   for block in getattr(candidate, stage)]
    if any(g is None or not torch.isfinite(g).all() for g in delta_grads):
        raise AssertionError("WFR delta gradient is missing or non-finite")
    if not any(float(g.abs().sum()) > 0 for g in delta_grads):
        raise AssertionError("all WFR delta gradients are unexpectedly zero")
    gradient_norm = torch.nn.utils.clip_grad_norm_(
        candidate.parameters(), protocol["common"]["gradient_clip"], error_if_nonfinite=True)
    optimizer.step()
    candidate.eval()
    with torch.inference_mode():
        candidate_after = candidate(inputs)
    update_max = float((candidate_after - candidate_before).abs().max())
    if not torch.isfinite(candidate_after).all() or update_max == 0.0:
        raise AssertionError("candidate update did not change the finite output")

    result = {
        "passed": True,
        "official_wtconv": {
            "input_shape": list(sample.shape), "output_shape": list(wave_output.shape),
            "input_and_parameter_gradients_finite": True,
        },
        "seed": seed,
        "baseline_parameters": baseline_count,
        "candidate_parameters": candidate_count,
        "added_parameters": candidate_count - baseline_count,
        "wrapped_ffn_count": len(wrapped),
        "target_stages": list(candidate.wfr_target_stages),
        "shared_parameters_bitwise_equal": True,
        "initial_output_max_abs_difference": equivalence_max,
        "loss": float(loss.detach()),
        "gradient_norm": float(gradient_norm),
        "updated_output_max_abs_difference": update_max,
        "note": "WTConv internal gradients may be zero on the first backward pass because delta is zero initialized; delta gradients are checked explicitly.",
        "protocol_sha256": sha256(ROOT / "configs" / "protocol.json"),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
