"""After NAFNet finishes, train/test three frozen confirmatory K3 closure ablations."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time

ROOT = Path("/root/autodl-tmp/external_baselines_1107")
RUNNER = ROOT / "external_runner"
BATCH = ROOT / "batch1_1108"
OUT = BATCH / "k3_closure"
TEST = BATCH / "k3_closure_test"
DATA = Path("/root/autodl-tmp/osts_lwtformer")
PYTHON = ROOT / "venv/bin/python"
SEED = 20261022
ARCHES = ("local_k3_default_restormer", "local_k3_enc2_restormer", "local_k3_enc23_restormer")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def event(name, **fields):
    record = {"event": name, "utc": datetime.now(timezone.utc).isoformat(), **fields}
    with (BATCH / "k3_closure_queue.log").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")
        stream.flush()
    print(json.dumps(record), flush=True)


def run(command, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a" if log.exists() else "w", encoding="utf-8") as stream:
        subprocess.run([str(x) for x in command], cwd=RUNNER, stdout=stream, stderr=subprocess.STDOUT, check=True)


def wait_for_nafnet():
    marker = BATCH / "NAFNET_CONFIRMATION_COMPLETE"
    deadline = time.monotonic() + 6 * 3600
    while not marker.exists():
        log = BATCH / "nafnet_confirm_queue.log"
        if log.exists():
            for line in log.read_text().splitlines():
                if '"nafnet_confirmation_failed"' in line:
                    raise RuntimeError(f"NAFNet confirmation failed: {line}")
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out waiting for NAFNet confirmation")
        time.sleep(30)
    event("nafnet_confirmation_observed_complete")


def main():
    wait_for_nafnet()
    plan = BATCH / "k3_closure_plan.json"
    plan.write_text(json.dumps({
        "status": "frozen_confirmatory_closure_not_model_selection",
        "final_model_unchanged": "local_k3_restormer",
        "seed": SEED,
        "variants": list(ARCHES),
        "training_updates": 12000,
        "selection_within_each_run": "highest validation PSNR",
        "test_policy": "independent test after each 12k run; results are not used to change the final model",
        "structure_report": str(BATCH / "k3_closure_structure.json"),
        "config_sha256": sha256(RUNNER / "configs" / "extra_k3_closure.json"),
        "data_sha256": {name: sha256(DATA / name) for name in ("train_input_path.npz", "train_target_path.npz", "val_input_path.npz", "val_target_path.npz", "test_input_path.npz", "test_target_path.npz")},
    }, indent=2), encoding="utf-8")
    event("k3_closure_started", plan_sha256=sha256(plan))
    run([PYTHON, RUNNER / "verify_lr_ablations.py", "--output", BATCH / "k3_closure_structure.json"], BATCH / "k3_closure_structure.log")
    event("k3_closure_structure_passed")
    for arch in ARCHES:
        run_dir = OUT / f"{arch}_s{SEED}"
        test_dir = TEST / f"{arch}_s{SEED}"
        status_path = run_dir / "status.json"
        complete = status_path.exists() and json.loads(status_path.read_text()).get("complete") and json.loads(status_path.read_text()).get("step") == 12000
        if not complete:
            event("k3_closure_training_started", arch=arch, resumed=(run_dir / "last.pth").exists())
            run([PYTHON, RUNNER / "train.py", "--arch", arch, "--seed", SEED, "--data-dir", DATA, "--output", run_dir, "--microbatch", 8, "--validation-batch", 8, "--max-seconds", 21600, "--until-step", 12000], run_dir / "train.log")
        status = json.loads(status_path.read_text())
        if not status.get("complete") or status.get("step") != 12000:
            raise RuntimeError(f"Incomplete closure training: {status}")
        event("k3_closure_training_finished", arch=arch, best_step=status["best_step"], best_psnr=status["best_psnr"])
        event("k3_closure_test_started", arch=arch)
        run([PYTHON, RUNNER / "evaluate_k3_closure_test.py", "--arch", arch, "--seed", SEED, "--data-dir", DATA, "--run-dir", run_dir, "--plan", plan, "--output", test_dir], test_dir / "test.log")
        summary = json.loads((test_dir / "summary.json").read_text())
        event("k3_closure_test_finished", arch=arch, **summary["summary"])
    (BATCH / "K3_CLOSURE_COMPLETE").touch()
    event("k3_closure_finished")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        event("k3_closure_failed", error=repr(exc))
        raise
