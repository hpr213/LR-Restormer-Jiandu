import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import (
    ConvNeXt_Tiny_Weights,
    ResNet50_Weights,
    convnext_tiny,
    resnet50,
)

BASE = Path("/root/autodl-tmp/downstream_recognition_1206")
DATA = BASE / "data"
SEED = 20261022
BATCH = 128
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def atomic_json(path: Path, obj: dict | list) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def preprocess_batch(
    imgs_u8: np.ndarray,
    device: torch.device,
    mean: torch.Tensor,
    std: torch.Tensor,
    augment: bool = False,
) -> torch.Tensor:
    x = torch.from_numpy(imgs_u8.copy()).to(device, non_blocking=True).float()
    x = x.div_(255.0).unsqueeze(1)
    x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False).clamp_(0.0, 1.0)
    if augment:
        b = x.shape[0]
        angles = (torch.rand(b, device=device) * 8.0 - 4.0) * (math.pi / 180.0)
        scales = torch.rand(b, device=device) * 0.10 + 0.95
        tx = (torch.rand(b, device=device) * 0.08 - 0.04) * 2.0
        ty = (torch.rand(b, device=device) * 0.08 - 0.04) * 2.0
        cos_a = torch.cos(angles) / scales
        sin_a = torch.sin(angles) / scales
        theta = torch.zeros(b, 2, 3, device=device, dtype=torch.float32)
        theta[:, 0, 0] = cos_a
        theta[:, 0, 1] = -sin_a
        theta[:, 0, 2] = tx
        theta[:, 1, 0] = sin_a
        theta[:, 1, 1] = cos_a
        theta[:, 1, 2] = ty
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False).clamp_(0.0, 1.0)
    x = x.repeat(1, 3, 1, 1)
    return (x - mean) / std


@torch.no_grad()
def evaluate_val(
    model: nn.Module,
    val_imgs: np.ndarray,
    val_y: np.ndarray,
    device: torch.device,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> tuple[float, float]:
    model.eval()
    top1 = 0
    top5 = 0
    n = len(val_y)
    y_t = torch.from_numpy(val_y).to(device)
    for s in range(0, n, BATCH):
        xb = preprocess_batch(val_imgs[s : s + BATCH], device, mean, std, augment=False)
        yb = y_t[s : s + BATCH]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(xb)
        _, pred5 = logits.topk(5, dim=1)
        top1 += int((pred5[:, 0] == yb).sum().item())
        top5 += int((pred5 == yb.unsqueeze(1)).any(dim=1).sum().item())
    return top1 / n, top5 / n


def build_model(arch: str, num_classes: int) -> tuple[nn.Module, int, float, str]:
    if arch == "convnext_tiny":
        m = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
        return m, 15, 3e-4, "ConvNeXt_Tiny_Weights.DEFAULT"
    if arch == "resnet50":
        m = resnet50(weights=ResNet50_Weights.DEFAULT)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m, 20, 5e-4, "ResNet50_Weights.DEFAULT"
    raise ValueError(arch)


def train_one(
    arch: str,
    tr_imgs: np.ndarray,
    tr_y: np.ndarray,
    va_imgs: np.ndarray,
    va_y: np.ndarray,
    num_classes: int,
    device: torch.device,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> None:
    out = BASE / "evaluators" / arch
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "training.json"
    if report_path.exists():
        prev = json.loads(report_path.read_text(encoding="utf-8"))
        if prev.get("complete") and (out / "best.pth").exists():
            print(f"[SKIP] Evaluator {arch} already complete (val_top1={prev['best_val_top1']:.4f}).", flush=True)
            return

    seed_all(SEED)
    model, epochs, lr, pretrained_tag = build_model(arch, num_classes)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    n_tr = len(tr_y)
    steps_per_epoch = n_tr // BATCH
    total_steps = epochs * steps_per_epoch
    warmup_steps = steps_per_epoch

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(1e-2, 0.5 * (1.0 + math.cos(math.pi * prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    report = {
        "complete": False,
        "arch": arch,
        "seed": SEED,
        "epochs": epochs,
        "batch": BATCH,
        "lr": lr,
        "weight_decay": 0.05,
        "label_smoothing": 0.1,
        "precision": "bfloat16 autocast",
        "pretrained": pretrained_tag,
        "train_instances": n_tr,
        "val_instances": len(va_y),
        "num_classes": num_classes,
        "gpu": torch.cuda.get_device_name(0),
        "history": [],
    }
    atomic_json(report_path, report)

    best_top1 = -1.0
    best_top5 = -1.0
    best_epoch = 0
    t0 = time.perf_counter()
    np_rng = np.random.default_rng(SEED)

    for epoch in range(1, epochs + 1):
        model.train()
        perm = np_rng.permutation(n_tr)
        loss_sum = 0.0
        for step_idx in range(steps_per_epoch):
            ids = perm[step_idx * BATCH : (step_idx + 1) * BATCH]
            xb = preprocess_batch(tr_imgs[ids], device, mean, std, augment=True)
            yb = torch.from_numpy(tr_y[ids]).to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xb)
                loss = loss_fn(logits.float(), yb)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += float(loss.detach().item())

        val_top1, val_top5 = evaluate_val(model, va_imgs, va_y, device, mean, std)
        avg_loss = loss_sum / steps_per_epoch
        elapsed = time.perf_counter() - t0
        report["history"].append(
            {
                "epoch": epoch,
                "train_loss": avg_loss,
                "val_top1": val_top1,
                "val_top5": val_top5,
                "elapsed_seconds": elapsed,
            }
        )
        if val_top1 > best_top1:
            best_top1 = val_top1
            best_top5 = val_top5
            best_epoch = epoch
            tmp_ckpt = out / "best.pth.tmp"
            torch.save(model.state_dict(), tmp_ckpt)
            tmp_ckpt.replace(out / "best.pth")
        report.update(
            {
                "best_epoch": best_epoch,
                "best_val_top1": best_top1,
                "best_val_top5": best_top5,
            }
        )
        atomic_json(report_path, report)
        print(
            f"[{arch}] epoch {epoch:02d}/{epochs} loss={avg_loss:.4f} val_top1={val_top1:.4f} val_top5={val_top5:.4f} ({elapsed:.1f}s)",
            flush=True,
        )

    report.update(
        {
            "complete": True,
            "elapsed_seconds": time.perf_counter() - t0,
            "checkpoint_sha256": sha256(out / "best.pth"),
        }
    )
    atomic_json(report_path, report)
    print(f"[{arch}] COMPLETE best_epoch={best_epoch} best_val_top1={best_top1:.4f} best_val_top5={best_top5:.4f}", flush=True)
    del model
    torch.cuda.empty_cache()


def main() -> None:
    torch.set_num_threads(4)
    device = torch.device("cuda:0")
    mean = torch.tensor(IMAGENET_MEAN, device=device)[None, :, None, None]
    std = torch.tensor(IMAGENET_STD, device=device)[None, :, None, None]

    labels = json.loads((DATA / "labels.json").read_text(encoding="utf-8"))
    tr = np.load(DATA / "encoder_train_images.npz", allow_pickle=False)
    va = np.load(DATA / "encoder_val_images.npz", allow_pickle=False)
    tr_imgs, tr_y = tr["images"], tr["y"].astype(np.int64)
    va_imgs, va_y = va["images"], va["y"].astype(np.int64)
    print(f"Loaded train={tr_imgs.shape}, val={va_imgs.shape}, classes={len(labels)}", flush=True)

    for arch in ("convnext_tiny", "resnet50"):
        train_one(arch, tr_imgs, tr_y, va_imgs, va_y, len(labels), device, mean, std)


if __name__ == "__main__":
    main()
