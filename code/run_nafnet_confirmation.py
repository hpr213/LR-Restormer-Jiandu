"""Train/test NAFNet-32 on two additional frozen seeds."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path("/root/autodl-tmp/external_baselines_1107")
RUNNER = ROOT / "external_runner"
BATCH = ROOT / "batch1_1108"
OUT = BATCH / "external_confirm"
TEST = BATCH / "external_confirm_test"
DATA = Path("/root/autodl-tmp/osts_lwtformer")
PYTHON = ROOT / "venv/bin/python"
SEEDS = (20261023, 20261024)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def event(name, **fields):
    record = {"event": name, "utc": datetime.now(timezone.utc).isoformat(), **fields}
    with (BATCH / "nafnet_confirm_queue.log").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")
        stream.flush()
    print(json.dumps(record), flush=True)


def run(command, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a" if log.exists() else "w", encoding="utf-8") as stream:
        subprocess.run([str(x) for x in command], cwd=RUNNER, stdout=stream, stderr=subprocess.STDOUT, check=True)


def main():
    plan = BATCH / "nafnet_confirm_test_plan.json"
    plan.write_text(json.dumps({
        "status": "frozen_before_nafnet_confirmation",
        "arch": "nafnet32",
        "seeds": list(SEEDS),
        "training_updates": 12000,
        "selection": "highest validation PSNR; test not used",
        "test_policy": "independent test after each complete 12k run; no test tuning",
        "data_sha256": {name: sha256(DATA / name) for name in ("train_input_path.npz", "train_target_path.npz", "val_input_path.npz", "val_target_path.npz", "test_input_path.npz", "test_target_path.npz")},
    }, indent=2), encoding="utf-8")
    event("nafnet_confirmation_started", plan_sha256=sha256(plan))
    for seed in SEEDS:
        run_dir = OUT / f"nafnet32_s{seed}"
        test_dir = TEST / f"nafnet32_s{seed}"
        status_path = run_dir / "status.json"
        complete = status_path.exists() and json.loads(status_path.read_text()).get("complete") and json.loads(status_path.read_text()).get("step") == 12000
        if not complete:
            event("nafnet_training_started", seed=seed, resumed=(run_dir / "last.pth").exists())
            run([PYTHON, RUNNER / "train.py", "--arch", "nafnet32", "--seed", seed, "--data-dir", DATA, "--output", run_dir, "--microbatch", 8, "--validation-batch", 8, "--max-seconds", 7200, "--until-step", 12000], run_dir / "train.log")
        status = json.loads(status_path.read_text())
        if not status.get("complete") or status.get("step") != 12000:
            raise RuntimeError(f"Incomplete NAFNet training: {status}")
        event("nafnet_training_finished", seed=seed, best_step=status["best_step"], best_psnr=status["best_psnr"])
        event("nafnet_test_started", seed=seed)
        run([PYTHON, RUNNER / "evaluate_external_test.py", "--arch", "nafnet32", "--seed", seed, "--data-dir", DATA, "--run-dir", run_dir, "--plan", plan, "--output", test_dir], test_dir / "test.log")
        summary = json.loads((test_dir / "summary.json").read_text())
        event("nafnet_test_finished", seed=seed, **summary["summary"])
    (BATCH / "NAFNET_CONFIRMATION_COMPLETE").touch()
    event("nafnet_confirmation_finished")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        event("nafnet_confirmation_failed", error=repr(exc))
        raise
