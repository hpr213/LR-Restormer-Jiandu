"""Run four frozen external baselines through 12k training, then unified independent testing."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path("/root/autodl-tmp/external_baselines_1107")
RUNNER = ROOT / "external_runner"
BATCH = ROOT / "batch1_1108"
OUT = BATCH / "external_full"
TEST = BATCH / "external_full_test"
DATA = Path("/root/autodl-tmp/osts_lwtformer")
PYTHON = ROOT / "venv/bin/python"
SEED = 20261022
MODELS = ("nafnet32", "uformer", "mirnetv2", "swinir")


def event(name, **fields):
    record = {"event": name, "utc": datetime.now(timezone.utc).isoformat(), **fields}
    with (BATCH / "external_full_queue.log").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")
        stream.flush()
    print(json.dumps(record), flush=True)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(command, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as stream:
        subprocess.run([str(x) for x in command], cwd=RUNNER, stdout=stream, stderr=subprocess.STDOUT, check=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    TEST.mkdir(parents=True, exist_ok=True)
    plan = BATCH / "external_test_plan.json"
    config_files = sorted((RUNNER / "configs").glob("*.json"))
    code_files = [RUNNER / name for name in ("train.py", "factory.py", "metrics.py", "evaluate_external_test.py")]
    code_files += [RUNNER / "archs" / name for name in ("swinir.py", "uformer.py", "mirnetv2.py", "nafnet.py")]
    plan.write_text(json.dumps({
        "status": "frozen_before_external_full_training",
        "seed": SEED,
        "models": list(MODELS),
        "training_updates": 12000,
        "selection": "highest validation PSNR; test not used",
        "test_policy": "unified independent test only after all four training runs complete",
        "test_images": 2296,
        "data_sha256": {name: sha256(DATA / name) for name in ("train_input_path.npz", "train_target_path.npz", "val_input_path.npz", "val_target_path.npz", "test_input_path.npz", "test_target_path.npz")},
        "config_sha256": {str(path.relative_to(RUNNER)): sha256(path) for path in config_files},
        "code_sha256": {str(path.relative_to(RUNNER)): sha256(path) for path in code_files},
    }, indent=2), encoding="utf-8")
    event("external_batch_started", plan_sha256=sha256(plan))
    for arch in MODELS:
        run_dir = OUT / f"{arch}_s{SEED}"
        if run_dir.exists() and (run_dir / "status.json").exists():
            status = json.loads((run_dir / "status.json").read_text())
            if status.get("complete") and status.get("step") == 12000:
                event("external_training_reused_complete", arch=arch)
                continue
        resuming = run_dir.exists() and (run_dir / "last.pth").exists()
        if run_dir.exists() and not resuming:
            raise FileExistsError(f"Refusing to overwrite incomplete run without checkpoint: {run_dir}")
        event("external_training_started", arch=arch, resumed=resuming)
        run([
            PYTHON, RUNNER / "train.py", "--arch", arch, "--seed", SEED,
            "--data-dir", DATA, "--output", run_dir, "--microbatch", 4 if arch == "swinir" else 8,
            "--validation-batch", 8, "--max-seconds", 7200, "--until-step", 12000,
        ], run_dir / ("train_resume.log" if resuming else "train.log"))
        status = json.loads((run_dir / "status.json").read_text())
        if not status.get("complete") or status.get("step") != 12000:
            raise RuntimeError(f"Training did not complete: {arch}: {status}")
        event("external_training_finished", arch=arch, best_step=status["best_step"], best_psnr=status["best_psnr"])
    for arch in MODELS:
        run_dir = OUT / f"{arch}_s{SEED}"
        test_dir = TEST / f"{arch}_s{SEED}"
        event("external_test_started", arch=arch)
        run([
            PYTHON, RUNNER / "evaluate_external_test.py", "--arch", arch, "--seed", SEED,
            "--data-dir", DATA, "--run-dir", run_dir, "--plan", plan, "--output", test_dir,
        ], test_dir / "test.log")
        summary = json.loads((test_dir / "summary.json").read_text())
        event("external_test_finished", arch=arch, **summary["summary"])
    (BATCH / "EXTERNAL_BASELINES_COMPLETE").touch()
    event("external_batch_finished")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        event("external_batch_failed", error=repr(exc))
        raise
