#!/usr/bin/env python3
"""Run the prepared second stage, then its untouched final/best test evaluation."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import traceback

from run_decider_latest_rating_ood import atomic_json, require_free_gpus, sha256

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/decider2b_v8_lora_movielens32m_enriched_stage2_10k_gpu0_5_6_7_v1"
TEST = ROOT / "runs/decider_movielens32m_stage2_final_best_test_v1"
READY = ROOT / "results/decider_movielens_stage2_launch_ready.json"
LOCK_HELD = False


def read(path):
    return json.loads(path.read_text())


def stopped():
    if (RUN / "campaign_cancel.json").exists():
        return True
    if (RUN / "control.json").exists():
        control = read(RUN / "control.json")
        return bool(control.get("stop") or control.get("save_and_stop") or control.get("action") in ("stop", "save_and_stop"))
    return False


def status(state, **values):
    atomic_json(RUN / "campaign_status.json", {"state": state, "pid": os.getpid(),
                "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"), **values})


def frozen_checks(proof):
    if proof.get("status") != "PASS":
        raise ValueError("Preparation has not passed all required checks")
    for relative, expected in proof["frozen_files_sha256"].items():
        if sha256(ROOT / relative) != expected:
            raise ValueError(f"Prepared artifact changed: {relative}")


def wait_for_resources(stage, proof):
    while True:
        if stopped():
            status("cancelled_before_" + stage)
            return False
        frozen_checks(proof)
        try:
            result = require_free_gpus((0, 5, 6, 7))
            for name in ("kev_gpu0_7.lock", "decider_gpu5_6.lock"):
                with (ROOT / "logs/runs" / name).open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            atomic_json(RUN / (stage + "_gpu_preflight.json"), result)
            return True
        except (RuntimeError, BlockingIOError, FileNotFoundError) as error:
            status("waiting_for_" + stage + "_gpus", reason=str(error))
            time.sleep(30)


def launch(stage, command):
    cancelled = False
    termination_time = None
    with (RUN / (stage + "_console.log")).open("ab", buffering=0) as log:
        process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        atomic_json(RUN / (stage + "_launch.json"), {"pid": process.pid, "argv": command,
                    "started_at": datetime.now().astimezone().isoformat(timespec="seconds")})
        while process.poll() is None:
            if stopped():
                cancelled = True
                if stage == "training":
                    control_path = RUN / "control.json"
                    control = read(control_path) if control_path.exists() else {}
                    if control.get("action") not in ("stop", "save_and_stop"):
                        atomic_json(control_path, {"action": "save_and_stop",
                                    "reason": "MovieLens campaign cancellation requested",
                                    "requested_at": datetime.now().astimezone().isoformat(timespec="seconds")})
                elif termination_time is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    termination_time = time.monotonic()
                elif time.monotonic() - termination_time > 60:
                    # This session contains only our own non-training evaluator.
                    os.killpg(process.pid, signal.SIGKILL)
                status(stage + "_stopping", child_pid=process.pid)
            else:
                status(stage, child_pid=process.pid, argv=command)
            time.sleep(15)
        if cancelled or stopped():
            status(stage + "_paused", child_pid=process.pid, exit_code=process.returncode)
            return False
        if process.returncode:
            raise RuntimeError(f"{stage} exited with code {process.returncode}; see {stage}_console.log")
        return True


def main():
    global LOCK_HELD
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Continue this stage's own saved optimizer state")
    parser.add_argument("--test-only", action="store_true", help="Continue final tests after a finished stage")
    args = parser.parse_args()
    os.chdir(ROOT)
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        LOCK_HELD = True
        proof = read(READY)
        frozen_checks(proof)
        if not args.test_only:
            if (RUN / "run_config.json").exists() and not args.resume:
                raise ValueError("Existing stage requires explicit --resume")
            old_run = Path(proof["previous_training_run"])
            if not (old_run / "STOPPED.json").is_file() and not (old_run / "FINISHED.json").is_file():
                raise ValueError("Previous KuaiSAR training has not been safely stopped")
            if not wait_for_resources("training", proof):
                return
            command = ["bash", "scripts/run_decider_movielens_stage2.sh"]
            if args.resume:
                command.extend(["--resume", "latest"])
            if not launch("training", command):
                return
            if (RUN / "STOPPED.json").exists() or stopped():
                status("training_paused_no_test_started")
                return
        if not (RUN / "FINISHED.json").is_file():
            raise ValueError("Training did not finish; refusing held-out test evaluation")
        progress = read(RUN / "FINISHED.json")["progress"]
        if (progress["epoch"], progress["update"], progress["questions_seen"]) != (2, 6250, 200000):
            raise ValueError("Finished training does not match the authorized two-epoch schedule")
        if not wait_for_resources("test", proof):
            return
        command = ["bash", "scripts/run_decider_movielens_stage2_test.sh"]
        if (TEST / "config.json").exists():
            command.append("--resume")
        if not launch("test", command):
            return
        if not (TEST / "COMPLETE").is_file():
            raise ValueError("Final test process exited without complete results")
        status("complete", training_run=str(RUN), test_results=str(TEST))


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException as error:
        if RUN.exists() and LOCK_HELD:
            status("failed", error=str(error), traceback=traceback.format_exc())
        raise
