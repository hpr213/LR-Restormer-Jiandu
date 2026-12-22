"""Initialization and update checks for the ordinary local-branch control."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from archs.local_restormer import LocalResidualFeedForward
from factory import ROOT, load_protocol, make_model, make_optimizer, sha256


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    protocol = load_protocol()
    seed = protocol["common"]["seeds"][0]
    baseline = make_model("restormer", seed, protocol).cuda().eval()
    control = make_model("local_restormer", seed, protocol).cuda().eval()
    original = dict(baseline.named_parameters())
    shared = dict(control.named_parameters())
    unequal = [name for name, value in original.items()
               if name not in shared or not torch.equal(value, shared[name])]
    if unequal:
        raise AssertionError(f"shared parameter mismatch: {unequal[:5]}")
    wrapped = [block for stage in control.local_target_stages for block in getattr(control, stage)
               if isinstance(block.ffn, LocalResidualFeedForward)]
    if len(wrapped) != 20:
        raise AssertionError(("unexpected control insertion count", len(wrapped)))
    generator = torch.Generator(device="cuda").manual_seed(7201)
    inputs = torch.rand((1, 1, 64, 64), device="cuda", generator=generator)
    with torch.inference_mode():
        reference = baseline(inputs)
        before = control(inputs)
    difference = float((reference - before).abs().max())
    if difference != 0.0:
        raise AssertionError(("nonzero initial control difference", difference))
    target = torch.rand((1, 1, 64, 64), device="cuda", generator=generator)
    optimizer = make_optimizer(control, "local_restormer", protocol)
    control.train()
    optimizer.zero_grad(set_to_none=True)
    loss = torch.nn.functional.l1_loss(control(inputs).float(), target)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(control.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    control.eval()
    with torch.inference_mode():
        after = control(inputs)
    change = float((after - before).abs().max())
    if not torch.isfinite(after).all() or change == 0.0:
        raise AssertionError("control did not update")
    result = {
        "passed": True, "seed": seed, "wrapped_ffn_count": len(wrapped),
        "baseline_parameters": sum(p.numel() for p in baseline.parameters()),
        "control_parameters": sum(p.numel() for p in control.parameters()),
        "shared_parameters_bitwise_equal": True,
        "initial_output_max_abs_difference": difference,
        "loss": float(loss.detach()), "gradient_norm": float(norm),
        "updated_output_max_abs_difference": change,
        "protocol_sha256": sha256(ROOT / "configs" / "protocol.json"),
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
