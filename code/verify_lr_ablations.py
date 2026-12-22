"""Structural and initialization checks for the first LR-Restormer ablation batch."""
import argparse
import json
from pathlib import Path

import torch

from archs.local_restormer import LocalResidualFeedForward
from factory import load_protocol, make_model

EXPECTED = {
    "local_k3_restormer": (20, 3, "zero"),
    "local_k7_restormer": (20, 7, "zero"),
    "local_default_restormer": (20, 5, "default"),
    "local_enc2_restormer": (6, 5, "zero"),
    "local_enc23_restormer": (12, 5, "zero"),
    "local_k3_default_restormer": (20, 3, "default"),
    "local_k3_enc2_restormer": (6, 3, "zero"),
    "local_k3_enc23_restormer": (12, 3, "zero"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    protocol = load_protocol()
    seed = 20261022
    baseline = make_model("restormer", seed, protocol).cuda().eval()
    baseline_parameters = dict(baseline.named_parameters())
    generator = torch.Generator(device="cuda").manual_seed(7201)
    inputs = torch.rand((1, 1, 64, 64), device="cuda", generator=generator)
    with torch.inference_mode():
        reference = baseline(inputs)
    results = []
    for arch, (expected_count, kernel, initialization) in EXPECTED.items():
        model = make_model(arch, seed, protocol).cuda().eval()
        shared = dict(model.named_parameters())
        unequal = [name for name, value in baseline_parameters.items()
                   if name not in shared or not torch.equal(value, shared[name])]
        if unequal:
            raise AssertionError(f"{arch}: shared parameter mismatch: {unequal[:5]}")
        wrapped = [block.ffn for stage in model.local_target_stages for block in getattr(model, stage)
                   if isinstance(block.ffn, LocalResidualFeedForward)]
        assert len(wrapped) == expected_count
        assert all(ffn.local.kernel_size == (kernel, kernel) for ffn in wrapped)
        assert all(ffn.projection_init == initialization for ffn in wrapped)
        if initialization == "zero":
            assert all(torch.count_nonzero(ffn.delta.weight) == 0 and torch.count_nonzero(ffn.delta.bias) == 0
                       for ffn in wrapped)
        else:
            assert any(torch.count_nonzero(ffn.delta.weight) > 0 for ffn in wrapped)
        with torch.inference_mode():
            output = model(inputs)
        difference = float((reference - output).abs().max())
        if initialization == "zero" and difference != 0.0:
            raise AssertionError(f"{arch}: zero initialization is not identity: {difference}")
        if initialization == "default" and difference == 0.0:
            raise AssertionError(f"{arch}: default initialization unexpectedly remained identity")
        results.append({
            "arch": arch, "wrapped_ffn_count": len(wrapped), "kernel_size": kernel,
            "projection_init": initialization, "parameters": sum(p.numel() for p in model.parameters()),
            "shared_parameters_bitwise_equal": True,
            "initial_output_max_abs_difference": difference,
        })
        del model
        torch.cuda.empty_cache()
    report = {"passed": True, "seed": seed, "torch": torch.__version__,
              "gpu": torch.cuda.get_device_name(), "variants": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
