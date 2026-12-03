#!/usr/bin/env python3
"""Read-only checkpoint/reference audit before and after same-config smoke resume."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "vendor/decider")]
from decider_usersim.data import sha256_file
from decider_usersim.runtime import atomic_json
from decider_usersim.stage3_new50k_data import Stage3FreshDataset

spec = importlib.util.spec_from_file_location("audited_new50k_trainer", ROOT / "scripts/train_decider_stage3_new50k.py")
trainer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trainer)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def structure_fingerprint(value):
    """Hash actual checkpoint state values, independent of pickle/device metadata."""
    digest = hashlib.sha256()
    def visit(item):
        if torch.is_tensor(item):
            tensor = item.detach().cpu().contiguous()
            digest.update(str(("torch", str(tensor.dtype), tuple(tensor.shape))).encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, np.ndarray):
            digest.update(str(("numpy", str(item.dtype), tuple(item.shape))).encode())
            digest.update(item.tobytes(order="C"))
        elif isinstance(item, dict):
            digest.update(b"dict{")
            for key in sorted(item, key=lambda x: (type(x).__name__, repr(x))):
                visit(key); visit(item[key])
            digest.update(b"}")
        elif isinstance(item, (list, tuple)):
            digest.update((type(item).__name__ + "[").encode())
            for member in item:
                visit(member)
            digest.update(b"]")
        elif isinstance(item, np.generic):
            visit(item.item())
        else:
            digest.update((type(item).__name__ + ":" + json.dumps(item, allow_nan=False)).encode())
    visit(value)
    return digest.hexdigest()


def audit(run, phase):
    run = Path(run).resolve()
    config = read(run / "run_config.json")
    require(config["stage"] == trainer.STAGE and config["smoke"] is True, "Wrong smoke stage")
    for key, expected in {"n_train": 96, "n_validation": 16, "max_updates": 2, "epochs": 2,
                          "global_batch": 48, "micro_max_rows": 12, "micro_max_tokens": 120576,
                          "world_size": 4, "max_length": 10000, "eval_every": 1,
                          "reward_weight": .6, "ce_weight": .4, "kl_weight": .001,
                          "physical_devices": [0, 3, 6, 7]}.items():
        require(config[key] == expected, "Unexpected smoke configuration: " + key)
    for name, digest in config["source_sha256"].items():
        require(sha256_file(ROOT / name) == digest, "Source drift: " + name)
        require(sha256_file(run / "provenance" / name) == digest, "Saved source drift: " + name)
    require(not list(run.glob("FAILED_rank*.json")), "A smoke rank failed")
    require(read(run / "initial_exit.json")["returncode"] == 0, "Initial torchrun failed")
    require(read(run / "STOPPED.json")["progress"]["update"] == 2, "Smoke did not stop at update two")
    initialization = Path(config["init_adapter"])
    expected_init = "4b78f64c67ccf18e80bef736a79c519e272c4272091fc39e36d1bf3894cf1377"
    require(sha256_file(initialization / "adapter_model.safetensors") == expected_init, "Wrong initial weights")
    checkpoints = {step: run / "checkpoints" / f"step_{step:08d}" for step in (0, 1, 2)}
    for directory in checkpoints.values():
        trainer.validate_checkpoint(directory, run, config)
    original = load_file(str(initialization / "adapter_model.safetensors"))
    baseline = load_file(str(checkpoints[0] / "adapter_model.safetensors"))
    trained = load_file(str(checkpoints[2] / "adapter_model.safetensors"))
    require(original.keys() == baseline.keys() == trained.keys() and len(trained) == 372, "LoRA tensor coverage changed")
    require(all(torch.equal(original[k], baseline[k]) for k in original), "Step zero differs from Stage2")
    require(all(torch.isfinite(t).all() for t in trained.values()), "Nonfinite trained adapter")
    changed = [name for name in baseline if not torch.equal(baseline[name], trained[name])]
    require(len(changed) == 372, "Not every expected LoRA tensor changed during real updates")
    zero = torch.load(checkpoints[0] / "trainer_state.pt", map_location="cpu", weights_only=False)
    final = torch.load(checkpoints[2] / "trainer_state.pt", map_location="cpu", weights_only=False)
    require(zero["optimizer"]["state"] == {} and zero["scheduler"]["last_epoch"] == 0, "Initial optimizer was not fresh")
    require(final["scheduler"]["last_epoch"] == 2, "Scheduler did not advance twice")
    require(len(final["optimizer"]["state"]) == 372, "Optimizer adapter state coverage differs")
    for state in final["optimizer"]["state"].values():
        require(float(state["step"]) == 2, "Optimizer step differs")
        require(all(torch.isfinite(v).all() for v in state.values() if torch.is_tensor(v)), "Nonfinite optimizer state")
    progress = final["progress"]
    require((progress["update"], progress["epoch"], progress["next_batch"], progress["questions_seen"]) == (2, 1, 0, 96),
            "Smoke exact question/update accounting changed")
    require(final["config"] == config and read(checkpoints[2] / "progress.json") == progress, "Checkpoint metadata differs")
    require(len(final["rng_by_rank"]) == 4, "Missing rank RNG state")
    for rng in final["rng_by_rank"]:
        require(set(rng) == {"python", "numpy", "torch", "cuda"} and rng["cuda"] is not None, "Incomplete rank RNG state")
    state_fingerprints = {key: structure_fingerprint(final[key]) for key in ("optimizer", "scheduler", "rng_by_rank")}
    logs = [json.loads(line) for line in (run / "training.jsonl").open()]
    updates = [row for row in logs if row["event"] == "train"]
    require([row["update"] for row in updates] == [1, 2], "Unexpected, missing or repeated optimizer updates")
    for row in updates:
        require(row["questions"] == 48 and math.isfinite(row["grad_norm"]), "Invalid update accounting/gradient norm")
        for name in trainer.STAT_NAMES:
            require(math.isfinite(row[name]), "Nonfinite RL training metric: " + name)
        require(0 <= row["expected_reward"] <= 1 and row["ce"] >= 0 and row["kl"] >= -1e-7, "Invalid loss component")
    gradients = [row for row in logs if row["event"] == "first_backward_validation"]
    require(len(gradients) == 1 and gradients[0]["trainable_tensors"] == 372
            and gradients[0]["nonzero_gradient_tensors"] == 372 and gradients[0]["frozen_gradient_tensors"] == 0,
            "Adapter-only gradient guard did not pass")
    loaded = [row for row in logs if row["event"] == "model_loaded"]
    require(all(row["physical_devices"] == "0,3,6,7" and row["trainable_parameters"] == 16819200 for row in loaded),
            "Wrong physical GPUs or trainable structure")
    identity = trainer.reference_identity(config)
    require(read(run / "reference/identity.json") == identity, "Reference identity differs")
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    reference_root = read(run / "reference/COMPLETE")
    require(reference_root["identity_sha256"] == identity_hash, "Reference root identity differs")
    reference_rows = {}
    for split, count in (("train", 96), ("validation", 16)):
        dataset = Stage3FreshDataset(config["data"], split)
        covered = []
        for rank in range(4):
            part = run / "reference" / split / f"rank_{rank}"
            seal = read(part / "COMPLETE")
            assigned = list(range(rank, count, 4))
            require(seal["n_records"] == len(assigned) and seal["identity_sha256"] == identity_hash, "Reference rank count differs")
            root_spec = reference_root["shards"][split][rank]
            require(root_spec["file"] == str((part / "COMPLETE").relative_to(run / "reference"))
                    and root_spec["sha256"] == sha256_file(part / "COMPLETE"), "Reference rank seal differs")
            records = []
            for chunk, entry in enumerate(seal["files"]):
                path = run / "reference" / entry["file"]
                require(sha256_file(path) == entry["sha256"], "Reference data SHA differs")
                indices = assigned[chunk * config["reference_shard_rows"]:(chunk + 1) * config["reference_shard_rows"]]
                records.extend(trainer.shard_read(path, indices, dataset, identity_hash))
            require([r["index"] for r in records] == assigned, "Reference rank row coverage differs")
            covered.extend(assigned)
        require(sorted(covered) == list(range(count)), "Global reference row coverage differs")
        reference_rows[split] = count
    for step in (0, 1):
        metrics = read(run / "evaluations" / f"validation_step{step:08d}.json")
        require(metrics["overall"]["n"] == 16 and math.isfinite(metrics["overall"]["loss"]), "Validation metrics absent/nonfinite")
    baseline_metrics = read(run / "evaluations/validation_step00000000.json")["overall"]
    require(abs(baseline_metrics["kl"]) < 1e-10 and abs(baseline_metrics["reward_gain"]) < 1e-10, "Step-zero policy/reference mismatch")
    result = {"status": "PASS", "phase": phase, "created_at": datetime.now(timezone.utc).isoformat(),
              "run": str(run), "source_sha256": config["source_sha256"], "data_sha256": config["data_sha256"],
              "auditor_sha256": sha256_file(__file__), "physical_devices": [0, 3, 6, 7], "world_size": 4,
              "global_batch": 48, "micro_max_rows": 12, "micro_max_tokens": 120576,
              "initial_adapter_sha256": expected_init, "initial_adapter_tensors_exactly_equal": 372,
              "changed_adapter_tensors": len(changed), "trainable_parameters": 16819200,
              "frozen_gradient_tensors": 0, "finite_rl_metrics_and_gradients": True,
              "reference_rows": reference_rows, "reference_identity_sha256": identity_hash,
              "reference_complete_sha256": sha256_file(run / "reference/COMPLETE"),
              "initial_optimizer_empty": True, "optimizer_adapter_states": 372,
              "scheduler_last_epoch": 2, "rng_rank_count": 4, "state_fingerprints": state_fingerprints,
              "final_adapter_sha256": sha256_file(checkpoints[2] / "adapter_model.safetensors"),
              "progress": progress, "train_update_count": len(updates),
              "peak_gpu_memory_gb": max(row["peak_gpu_memory_gb"] for row in updates),
              "peak_gpu_reserved_gb": max(row["peak_gpu_reserved_gb"] for row in updates),
              "train_metrics": [{k: row[k] for k in ("update", "loss", "expected_reward", "ce", "kl", "grad_norm", "lr")} for row in updates]}
    before_path = run / "smoke_audit_before_resume.json"
    if phase == "before_resume":
        require(not before_path.exists(), "Immutable initial fingerprint already exists")
        require(progress["last_eval_step"] == 1, "Unexpected initial evaluation cursor")
        atomic_json(before_path, result)
    else:
        before = read(before_path)
        require(read(run / "resume_exit.json")["returncode"] == 0, "Resume torchrun failed")
        require(progress["last_eval_step"] == 2, "Resume did not finish pending evaluation")
        require(read(run / "evaluations/validation_step00000002.json")["overall"]["n"] == 16, "Pending step2 validation absent")
        for key in ("source_sha256", "data_sha256", "reference_identity_sha256", "reference_complete_sha256",
                    "final_adapter_sha256", "state_fingerprints", "train_update_count"):
            require(result[key] == before[key], "Resume unexpectedly changed " + key)
        result.update(resume_without_extra_updates=True, resume_optimizer_scheduler_rng_exact=True,
                      resume_reference_and_adapter_unchanged=True, resume_pending_evaluation_completed=True,
                      before_resume_audit_sha256=sha256_file(before_path))
        target = run / "smoke_audit.json"
        require(not target.exists(), "Final smoke audit already exists")
        atomic_json(target, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/decider_stage3_new50k_smoke_20261006")
    parser.add_argument("--phase", required=True, choices=("before_resume", "after_resume"))
    args = parser.parse_args()
    result = audit(args.run, args.phase)
    print(json.dumps({key: result[key] for key in ("status", "phase", "changed_adapter_tensors", "progress", "peak_gpu_memory_gb")}, allow_nan=False))
