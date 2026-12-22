"""Construct official baselines from the frozen protocol, without BasicSR training code."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
PROTOCOL_PATH = ROOT / "configs" / "protocol.json"


def load_protocol() -> dict:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    # New architectures use additive config files so existing run hashes remain valid.
    for path in sorted((ROOT / "configs").glob("extra_*.json")):
        extra = json.loads(path.read_text(encoding="utf-8"))
        overlap = protocol["models"].keys() & extra["models"].keys()
        if overlap:
            raise ValueError(f"duplicate model configuration: {sorted(overlap)}")
        protocol["models"].update(extra["models"])
    return protocol


def make_model(arch: str, seed: int, protocol: dict | None = None) -> torch.nn.Module:
    protocol = protocol or load_protocol()
    if arch not in protocol["models"]:
        raise ValueError(f"unknown architecture: {arch}")
    config = copy.deepcopy(protocol["models"][arch]["architecture"])
    # Seed immediately before model initialization. Optimizer construction must
    # not consume RNG. DropPath/dropout RNG is captured in each training checkpoint.
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if arch == "swinir":
        from archs.swinir import SwinIR
        model = SwinIR(**config)
    elif arch == "restormer":
        from archs.restormer import Restormer
        model = Restormer(**config)
    elif arch == "wfr_restormer":
        from archs.wfr_restormer import WFRRestormer
        model = WFRRestormer(**config)
    elif arch in {"local_restormer", "local_k3_restormer", "local_k7_restormer", "local_default_restormer", "local_enc2_restormer", "local_enc23_restormer", "local_k3_default_restormer", "local_k3_enc2_restormer", "local_k3_enc23_restormer"}:
        from archs.local_restormer import LocalResidualRestormer
        model = LocalResidualRestormer(**config)
    elif arch == "projection_only_restormer":
        from archs.projection_only_restormer import ProjectionOnlyRestormer
        model = ProjectionOnlyRestormer(**config)
    elif arch in {"msr_restormer", "car_restormer", "sar_restormer", "scr_restormer"}:
        from archs.residual_variants import ResidualVariantRestormer
        model = ResidualVariantRestormer(**config)
    elif arch == "uformer":
        from archs.uformer import Uformer
        model = Uformer(**config)
    elif arch == "mirnetv2":
        from archs.mirnetv2 import MIRNet_v2
        model = MIRNet_v2(**config)
    elif arch == "nafnet32":
        from archs.nafnet import NAFNet
        model = NAFNet(**config)
    elif arch == "mambair":
        from archs.mambair import MambaIR
        model = MambaIR(**config)
    else:
        raise ValueError(arch)
    if model.__class__.__name__ not in {"SwinIR", "Restormer", "WFRRestormer", "LocalResidualRestormer", "ProjectionOnlyRestormer", "ResidualVariantRestormer", "Uformer", "MIRNet_v2", "NAFNet", "MambaIR"}:
        raise AssertionError(model.__class__.__name__)
    return model


def make_optimizer(model: torch.nn.Module, arch: str, protocol: dict) -> torch.optim.Optimizer:
    config = protocol["models"][arch]
    cls = torch.optim.Adam if config["optimizer"] == "Adam" else torch.optim.AdamW
    return cls(model.parameters(), lr=config["lr"], betas=tuple(config["betas"]),
               weight_decay=config["weight_decay"], eps=1e-8)


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def code_hashes() -> dict[str, str]:
    return {str(path.relative_to(ROOT)): sha256(path)
            for path in sorted(ROOT.rglob("*.py")) if "__pycache__" not in path.parts}


def read_images(data_dir: Path, stem: str, count: int, device: str = "cuda") -> torch.Tensor:
    path = data_dir / f"{stem}.npz"
    # Only the explicitly selected paired arrays are read. Never silently fall
    # back to real_ref.npz or search for test labels in this function.
    with path.open("rb") as stream:
        array = __import__("numpy").load(stream, allow_pickle=False)["images"]
    expected = (count, 128, 128)
    if array.shape != expected or array.dtype.name != "uint8":
        raise AssertionError((str(path), array.shape, array.dtype))
    return torch.from_numpy(array).float().div_(255.0)[:, None].to(device)


def learning_rate(arch: str, step: int, protocol: dict) -> float:
    initial = float(protocol["models"][arch]["lr"])
    final = 1e-6
    total = int(protocol["common"]["total_updates"])
    import math
    return final + 0.5 * (initial - final) * (1 + math.cos(math.pi * (step - 1) / total))
