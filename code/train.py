"""Foreground, checkpointable external-baseline training. No test-data access."""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from factory import (ROOT, code_hashes, learning_rate, load_protocol, make_model,
                     make_optimizer, read_images, sha256)
from losses import (bamboo_slip_structure_loss, joint_training_loss,
                    l1_training_loss, lbci_training_loss,
                    multithreshold_lbci_training_loss)


def atomic_json(path: Path, value: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def atomic_torch(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def atomic_npz(path: Path, images: np.ndarray) -> None:
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, images=images)
    temporary.replace(path)


def batch_order(seed: int, epoch: int, count: int) -> torch.Tensor:
    values = list(range(count))
    random.Random(seed + epoch * 1000003).shuffle(values)
    return torch.tensor(values, dtype=torch.long, device="cuda")


@torch.inference_mode()
def predict_uint8(model: torch.nn.Module, images: torch.Tensor, batch_size: int) -> tuple[np.ndarray, float]:
    model.eval()
    outputs = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for values in images.split(batch_size):
            prediction = model(values).float().clamp_(0, 1)
            outputs.append(prediction.mul(255).round_().byte()[:, 0].cpu())
    torch.cuda.synchronize()
    return torch.cat(outputs).numpy(), time.perf_counter() - start


def validate(model: torch.nn.Module, images: torch.Tensor, targets: torch.Tensor,
             batch_size: int) -> tuple[float, np.ndarray, float]:
    prediction, seconds = predict_uint8(model, images, batch_size)
    target = targets.mul(255).round_().byte()[:, 0].cpu().numpy()
    mse = np.mean((prediction.astype(np.float64) - target.astype(np.float64)) ** 2, axis=(1, 2))
    psnr = np.where(mse == 0, 99.0, 10 * np.log10(255.0 ** 2 / np.maximum(mse, 1e-30)))
    return float(psnr.mean()), prediction, seconds


def loss_configuration(args: argparse.Namespace) -> dict:
    if args.loss_tau <= 0:
        raise ValueError("loss temperature tau must be positive")
    if min(args.lambda_c, args.lambda_h0, args.lambda_h2) < 0:
        raise ValueError("joint-loss weights must be nonnegative")
    if args.loss == "l1":
        return {"name": "l1"}
    if args.loss == "lbci":
        return {
            "name": "log_barrier_coverage_ink_only",
            "lambda_c": args.lambda_c,
            "lambda_h0": args.lambda_h0,
            "lambda_h2": args.lambda_h2,
            "tau": args.loss_tau,
            "epsilon": 1e-4,
            "coverage_term": "-log(soft_C + epsilon)",
            "false_ink_terms": "log1p(soft_H0), log1p(soft_H2)",
            "contains_l1_or_other_reconstruction_loss": False,
            "gradient_clip": 0.01,
            "learning_rate_scale": 0.01,
        }
    if args.loss == "mt_lbci":
        return {
            "name": "multithreshold_target_anchored_coverage_ink_only",
            "lambda_c": args.lambda_c,
            "lambda_h0": args.lambda_h0,
            "lambda_h2": args.lambda_h2,
            "tau": args.loss_tau,
            "threshold_offsets": [25, 35, 45],
            "coverage_term": "1-soft_C_t",
            "false_ink_terms": "soft_H0_t, soft_H2_t",
            "prediction_reference": "detached target median",
            "contains_l1_or_other_reconstruction_loss": False,
            "gradient_clip": 0.01,
            "learning_rate_scale": 0.01,
        }
    if args.loss == "bamboo":
        return {
            "name": "bamboo_slip_structure_original",
            "alpha": args.alpha,
            "beta": args.beta,
            "threshold_offset": args.threshold_offset,
            "radius": args.radius,
            "slope": args.slope,
            "warmup_l1_updates": args.structure_warmup,
            "coverage_term": "whole-image mean of soft missing-region weighted L1",
            "false_ink_term": "whole-image mean of soft background ink response",
            "implementation": "user-provided original formulas",
        }
    return {
        "name": "joint_l1_coverage_h0_h2",
        "lambda_c": args.lambda_c,
        "lambda_h0": args.lambda_h0,
        "lambda_h2": args.lambda_h2,
        "tau": args.loss_tau,
        "offset": 35.0 / 255.0,
        "tolerance_kernel": "5x5 square max-pool dilation",
        "prediction_median_gradient": "stopped",
        "coverage_batch_reduction": "mean over images with nonempty lost skeleton",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", required=True, choices=("swinir", "restormer", "wfr_restormer", "local_restormer", "local_k3_restormer", "local_k7_restormer", "local_default_restormer", "local_enc2_restormer", "local_enc23_restormer", "local_k3_default_restormer", "local_k3_enc2_restormer", "local_k3_enc23_restormer", "projection_only_restormer", "msr_restormer", "car_restormer", "sar_restormer", "scr_restormer", "uformer", "mirnetv2", "nafnet32", "mambair"))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--microbatch", required=True, type=int)
    parser.add_argument("--validation-batch", type=int, default=8)
    parser.add_argument("--max-seconds", type=float, default=240.0)
    parser.add_argument("--until-step", type=int)
    parser.add_argument(
        "--schedule-steps", type=int,
        help="cosine-schedule horizon; defaults to the protocol's original 12,000 updates")
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--loss", choices=("l1", "joint", "lbci", "mt_lbci", "bamboo"), default="l1")
    parser.add_argument("--lambda-c", type=float, default=0.1)
    parser.add_argument("--lambda-h0", type=float, default=0.01)
    parser.add_argument("--lambda-h2", type=float, default=0.01)
    parser.add_argument("--loss-tau", type=float, default=0.05)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--beta", type=float, default=0.2)
    parser.add_argument("--threshold-offset", type=float, default=35.0)
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--slope", type=float, default=20.0)
    parser.add_argument("--structure-warmup", type=int, default=2000)
    args = parser.parse_args()
    if args.microbatch <= 0 or 16 % args.microbatch != 0 or args.validation_batch <= 0:
        raise ValueError("microbatch must divide the effective batch of 16")
    loss_config = loss_configuration(args)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    protocol = load_protocol()
    common = protocol["common"]
    if args.seed not in common["seeds"]:
        raise ValueError("seed must be in the frozen protocol")
    total_updates = int(common["total_updates"])
    schedule_steps = args.schedule_steps or total_updates
    if schedule_steps <= 0 or schedule_steps > total_updates:
        raise ValueError("schedule-steps must be positive and no greater than the protocol horizon")
    until = min(args.until_step or schedule_steps, schedule_steps)
    schedule_protocol = {
        **protocol,
        "common": {**common, "total_updates": schedule_steps},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    last_path = args.output / "last.pth"
    started_step = 0
    checkpoint = None
    if last_path.exists():
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=True)
        started_step = int(checkpoint["step"])
    if until <= started_step:
        print(json.dumps({"status": "already_complete_for_requested_chunk", "step": started_step}), flush=True)
        return
    random.seed(args.seed)
    numpy_rng = np.random.default_rng(args.seed)
    model = make_model(args.arch, args.seed, protocol).cuda()
    optimizer = make_optimizer(model, args.arch, protocol)
    history = []
    if checkpoint is not None:
        if checkpoint["arch"] != args.arch or checkpoint["seed"] != args.seed:
            raise AssertionError("checkpoint identity mismatch")
        if checkpoint["microbatch"] != args.microbatch or checkpoint["protocol_sha256"] != sha256(ROOT / "configs" / "protocol.json"):
            raise AssertionError("cannot change microbatch or protocol when resuming")
        if checkpoint.get("schedule_steps", total_updates) != schedule_steps:
            raise AssertionError("cannot change the cosine-schedule horizon when resuming")
        if checkpoint.get("loss_config", {"name": "l1"}) != loss_config:
            raise AssertionError("cannot change loss function or its hyperparameters when resuming")
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        history = checkpoint["history"]
        random.setstate(checkpoint["python_rng"])
        numpy_rng.bit_generator.state = checkpoint["numpy_rng"]
        torch.set_rng_state(checkpoint["torch_rng"])
    if checkpoint is not None:
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
    model.train()
    data_dir = args.data_dir.resolve()
    inputs = read_images(data_dir, "train_input_path", protocol["data"]["train_count"])
    targets = read_images(data_dir, "train_target_path", protocol["data"]["train_count"])
    validation_inputs = read_images(data_dir, "val_input_path", protocol["data"]["validation_count"])
    validation_targets = read_images(data_dir, "val_target_path", protocol["data"]["validation_count"])
    if not last_path.exists():
        resolved = {
            "arch": args.arch, "seed": args.seed, "microbatch": args.microbatch,
            "validation_batch": args.validation_batch, "protocol": protocol,
            "effective_batch": 16, "schedule_steps": schedule_steps,
            "validation_every_updates": int(common["validation_every_updates"]),
            "selection": common["selection"], "loss_config": loss_config,
            "protocol_sha256": sha256(ROOT / "configs" / "protocol.json"),
            "code_sha256": code_hashes(),
            "data_sha256": {name: sha256(data_dir / name) for name in (
                "train_input_path.npz", "train_target_path.npz", "val_input_path.npz", "val_target_path.npz")},
            "device": torch.cuda.get_device_name(), "torch_version": torch.__version__,
            "parameters": sum(p.numel() for p in model.parameters()),
        }
        atomic_json(args.output / "resolved.json", resolved)
        atomic_json(args.output / "history.json", history)
    print(json.dumps({"status": "starting", "arch": args.arch, "seed": args.seed,
                      "loss_config": loss_config, "schedule_steps": schedule_steps,
                      "start_step": started_step + 1, "until_step": until,
                      "parameters": sum(p.numel() for p in model.parameters())}), flush=True)
    epoch_steps = math.ceil(len(inputs) / 16)
    order = batch_order(args.seed, started_step // epoch_steps, len(inputs))
    best_psnr = max((entry["val_psnr"] for entry in history), default=-math.inf)
    best_step = max(history, key=lambda entry: entry["val_psnr"])["step"] if history else None
    start = time.perf_counter()
    step = started_step
    reason = "requested_chunk_complete"
    while step < until:
        epoch, offset = divmod(step, epoch_steps)
        if offset == 0 and step > started_step:
            order = batch_order(args.seed, epoch, len(inputs))
        ids = order[offset * 16:min((offset + 1) * 16, len(inputs))]
        lr = learning_rate(args.arch, step + 1, schedule_protocol)
        if args.loss in ("lbci", "mt_lbci"):
            lr *= 0.01
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        component_totals: dict[str, float | int] = {}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for micro in ids.split(args.microbatch):
                prediction = model(inputs[micro]).float()
                if args.loss == "bamboo" and step < args.structure_warmup:
                    loss, components = l1_training_loss(prediction, targets[micro])
                elif args.loss == "bamboo":
                    loss, components = bamboo_slip_structure_loss(
                        prediction, inputs[micro], targets[micro],
                        alpha=args.alpha, beta=args.beta,
                        threshold_offset=args.threshold_offset, radius=args.radius,
                        slope=args.slope)
                elif args.loss == "joint":
                    loss, components = joint_training_loss(
                        prediction, inputs[micro], targets[micro],
                        lambda_c=args.lambda_c, lambda_h0=args.lambda_h0,
                        lambda_h2=args.lambda_h2, tau=args.loss_tau)
                elif args.loss == "lbci":
                    loss, components = lbci_training_loss(
                        prediction, inputs[micro], targets[micro],
                        lambda_c=args.lambda_c, lambda_h0=args.lambda_h0,
                        lambda_h2=args.lambda_h2, tau=args.loss_tau)
                elif args.loss == "mt_lbci":
                    loss, components = multithreshold_lbci_training_loss(
                        prediction, inputs[micro], targets[micro],
                        lambda_c=args.lambda_c, lambda_h0=args.lambda_h0,
                        lambda_h2=args.lambda_h2, tau=args.loss_tau)
                else:
                    loss, components = l1_training_loss(prediction, targets[micro])
                weight = len(micro) / len(ids)
                (loss * weight).backward()
                total_loss += float(loss.detach()) * weight
                for name, value in components.items():
                    if name == "coverage_valid_images" or name.startswith("valid_"):
                        component_totals[name] = int(component_totals.get(name, 0)) + int(value)
                    else:
                        component_totals[name] = float(component_totals.get(name, 0.0)) + float(value) * weight
        gradient_clip = 0.01 if args.loss in ("lbci", "mt_lbci") else common["gradient_clip"]
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip, error_if_nonfinite=True)
        optimizer.step()
        step += 1
        if step == 1 or step % 100 == 0:
            print(json.dumps({"step": step, "loss": total_loss,
                              "loss_components": component_totals, "lr": lr,
                              "grad_norm": float(gradient_norm), "elapsed_seconds": time.perf_counter() - start}), flush=True)
        should_validate = (step % int(common["validation_every_updates"]) == 0
                           or step == schedule_steps or step == until)
        if should_validate:
            val_psnr, predictions, seconds = validate(model, validation_inputs, validation_targets, args.validation_batch)
            record = {"step": step, "val_psnr": val_psnr, "validation_seconds": seconds,
                      "train_loss": total_loss, "train_loss_components": component_totals, "lr": lr}
            history.append(record)
            improved = val_psnr > best_psnr
            if improved:
                best_psnr, best_step = val_psnr, step
                atomic_torch(args.output / "best.pth", model.state_dict())
                atomic_npz(args.output / "best_val_predictions.npz", predictions)
                record["sha256"] = {
                    "weights": sha256(args.output / "best.pth"),
                    "predictions": sha256(args.output / "best_val_predictions.npz")}
            record["best"] = improved
            atomic_json(args.output / "history.json", history)
            print(json.dumps({"validation": record, "best_psnr": best_psnr, "best_step": best_step}), flush=True)
            model.train()
        if step % args.save_every == 0 or step == until or time.perf_counter() - start >= args.max_seconds:
            if step < until and time.perf_counter() - start >= args.max_seconds:
                reason = "time_budget_reached"
            state = {
                "step": step, "arch": args.arch, "seed": args.seed,
                "microbatch": args.microbatch, "protocol_sha256": sha256(ROOT / "configs" / "protocol.json"),
                "schedule_steps": schedule_steps, "loss_config": loss_config,
                "model": model.state_dict(), "optimizer": optimizer.state_dict(), "history": history,
                "python_rng": random.getstate(), "numpy_rng": numpy_rng.bit_generator.state,
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
            }
            atomic_torch(last_path, state)
            atomic_json(args.output / "status.json", {
                "complete": step == schedule_steps, "step": step, "reason": reason,
                "schedule_steps": schedule_steps, "until_step": until,
                "effective_batch": 16, "microbatch": args.microbatch,
                "validation_every_updates": int(common["validation_every_updates"]),
                "selection": common["selection"], "loss_config": loss_config,
                "best_psnr": best_psnr, "best_step": best_step,
                "seconds_this_process": time.perf_counter() - start,
                "last_sha256": sha256(last_path)})
            print(json.dumps({"checkpoint": step, "reason": reason}), flush=True)
            if reason == "time_budget_reached":
                break
    if not last_path.exists():
        raise AssertionError("no checkpoint saved")


if __name__ == "__main__":
    main()
