#!/usr/bin/env python3
"""CPU audit of the completed four-rank joint-RL epoch-boundary smoke.

Reads training artifacts only; writes smoke_audit.json after every check passes.
It never queries GPUs, loads a model, starts training, or alters checkpoints.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "vendor/decider")]
import numpy as np
import torch
from safetensors.torch import load_file

import train_decider_joint_rl as trainer
from decider_usersim.stage3_new50k_data import Stage3FreshDataset
from decider_usersim.joint_rl_objective import summarize_joint_rl_metrics


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def audit(directory, phase="after_resume"):
    require(phase in ("before_resume", "after_resume"), "Unknown audit phase")
    last = 2 if phase == "before_resume" else 4
    out = Path(directory).resolve()
    require(out == trainer.SMOKE_RUN.resolve(), "Audit accepts only the dedicated joint-RL smoke directory")
    evidence = {}
    def pin(path):
        path = Path(path).resolve()
        evidence[str(path)] = trainer.sha256_file(path)
        return evidence[str(path)]
    config = read(out / "run_config.json")
    required = {"stage": trainer.STAGE, "smoke": True, "epochs": 2, "n_train": 96, "n_validation": 16,
        "updates_per_epoch": 2, "total_updates": 4, "world_size": 4, "global_batch": 48,
        "micro_max_rows": 12, "micro_max_tokens": 120576, "eval_micro_max_rows": 12,
        "eval_micro_max_tokens": 120576, "max_length": 10000, "lr": 1e-6, "warmup": 50,
        "reward_weight": .7, "ce_weight": .3, "kl_weight": .001, "training_dropout": "disabled",
        "adaptation": "lora_only", "lora_r": 16, "lora_alpha": 32, "physical_devices": [0, 3, 6, 7]}
    require(all(config.get(k) == value for k, value in required.items()), "Smoke configuration differs from approved joint RL")
    require("stop_after_epoch" not in config and config.get("max_updates") == 0,
            "Epoch boundary must be runtime-only, with no max-update truncation")
    require(Path(config["data"]).resolve() == trainer.FRESH_DATA.resolve()
            and pin(trainer.FRESH_DATA / "manifest.json") == trainer.FRESH_DATA_SHA256 == config["data_sha256"],
            "Smoke did not use the exact frozen fresh50k dataset")
    pin(out / "run_config.json"); pin(trainer.FRESH_DATA / "COMPLETE")
    require(set(config["source_sha256"]) == set(trainer.SOURCES), "RL source inventory differs")
    for name, digest in config["source_sha256"].items():
        require(pin(ROOT / name) == digest and pin(out / "provenance" / name) == digest,
                "RL source or provenance changed: " + name)
    model = Path(config["model"])
    for name, digest in config["base_files_sha256"].items():
        require(pin(model / name) == digest, "Original base bytes changed")
    args = argparse.Namespace(**config)
    identity, policy, _ = trainer.verify_joint_sft_initialization(args, model, config["base_files_sha256"])
    require(policy["smoke"] is True and policy["step"] == 4 and policy["questions_seen"] == 192,
            "RL smoke reference is not the completed new SFT smoke final step4")
    require(identity == config["init_adapter_identity"] == config["reference_adapter_identity"]
            and policy == config["initialization_policy"]
            and policy["provenance_evidence_sha256"] == config["init_provenance_evidence_sha256"],
            "Actual SFT initialization/reference provenance differs from frozen RL config")
    for path, digest in config["init_provenance_evidence_sha256"].items():
        require(pin(path) == digest, "SFT initialization evidence changed")
    for name, digest in identity.items():
        require(pin(Path(config["init_adapter"]) / name) == digest, "SFT initialization adapter file changed")
    for label in (("epoch1",) if last == 2 else ("epoch1", "epoch2")):
        preflight = read(out / (label + "_gpu_preflight.json"))
        require([gpu["index"] for gpu in preflight["gpus"]] == [0, 3, 6, 7], "Actual launch GPU preflight differs")
        launch, exit_info = (read(out / (label + suffix)) for suffix in ("_launch.json", "_exit.json"))
        command = launch["command"]
        require(exit_info["returncode"] == 0 and "--nproc_per_node=4" in command
                and str(ROOT / "scripts/train_decider_joint_rl.py") in command and "--smoke" in command,
                "A real four-rank smoke launch did not finish successfully")
        require(command[command.index("--out") + 1] == str(out)
                and command[command.index("--init-adapter") + 1] == config["init_adapter"], "Smoke launch paths differ")
        if label == "epoch1":
            require("--resume" not in command and command[command.index("--stop-after-epoch") + 1] == "1",
                    "First smoke launch did not request the epoch1 boundary")
        else:
            require(command[command.index("--resume") + 1] == "auto" and "--stop-after-epoch" not in command,
                    "Second smoke launch did not continue the same two-epoch run")
        for suffix in ("_gpu_preflight.json", "_launch.json", "_exit.json"):
            pin(out / (label + suffix))
    events = [json.loads(line) for line in (out / "training.jsonl").read_text().splitlines()]
    pin(out / "training.jsonl")
    trains = [row for row in events if row["event"] == "train"]
    require([row["update"] for row in trains] == list(range(1, last + 1)), "Duplicate, missing or out-of-order optimizer updates")
    require([row["progress"]["update"] for row in events if row["event"] == "training_start"] == ([0] if last == 2 else [0, 2]),
            "Second process did not begin at the sealed epoch1 progress")
    loaded = [row for row in events if row["event"] == "model_loaded"]
    require(len(loaded) == last // 2 and all(row["physical_devices"] == "0,3,6,7" for row in loaded),
            "Actual model load did not use the four approved devices")
    gradients = [row for row in events if row["event"] == "first_backward_validation"]
    require([row["update"] for row in gradients] == ([1] if last == 2 else [1, 3])
            and all(row["nonzero_gradient_tensors"] > 0 and row["frozen_gradient_tensors"] == 0
                    and row["trainable_parameters"] > 0 and row["frozen_parameters"] > 0 for row in gradients),
            "Adapter-only nonzero gradient verification failed")
    require(any(row["event"] == "epoch_ready" and row["progress"]["update"] == 2 for row in events),
            "No actual epoch1 evaluation/checkpoint barrier was recorded")
    for epoch in range(last // 2):
        expected_order = trainer.epoch_order(96, config["seed"], epoch)
        observed = []
        for offset, row in enumerate(trains[epoch * 2:epoch * 2 + 2]):
            require(row["epoch"] == epoch and row["questions"] == 48
                    and row["global_indices"] == expected_order[offset * 48:(offset + 1) * 48],
                    "Actual smoke question order/coverage differs from resumed epoch order")
            observed.extend(row["global_indices"])
            require(all(isinstance(row.get(key), (int, float)) and math.isfinite(row[key]) for key in trainer.STAT_NAMES),
                    "Nonfinite RL training diagnostic")
            require(math.isclose(row["loss"], -.7 * row["expected_reward"] + .3 * row["ce"] + .001 * row["kl"],
                                 abs_tol=2e-6, rel_tol=2e-6), "Observed training loss has wrong objective weights")
        require(sorted(observed) == list(range(96)), "An epoch reused or omitted smoke questions")
    checkpoints = {step: out / "checkpoints" / f"step_{step:08d}" for step in range(0, last + 1, 2)}
    states = {}
    reference_sha = pin(out / "reference/COMPLETE")
    for step, path in checkpoints.items():
        trainer.validate_checkpoint(path, out, config)
        marker, progress = read(path / "COMPLETE"), read(path / "progress.json")
        require(marker["reference_complete_sha256"] == reference_sha, "Reference cache changed between initialization/epochs")
        require(progress["update"] == step and progress["epoch"] == step // 2
                and progress["questions_seen"] == step * 48 and progress["next_batch"] == 0
                and progress["last_eval_step"] == step, "Checkpoint accounting or validation boundary differs")
        state = torch.load(path / "trainer_state.pt", map_location="cpu", weights_only=False)
        require(state["config"] == config and state["progress"] == progress
                and state["scheduler"]["last_epoch"] == step and len(state["rng_by_rank"]) == 4,
                "Checkpoint optimizer/scheduler/RNG configuration differs")
        require(bool(state["optimizer"]["state"]) == bool(step), "Optimizer state was not fresh/preserved at the expected stage")
        for entry in state["optimizer"]["state"].values():
            require(float(entry["step"]) == step, "An optimizer tensor restarted or skipped updates")
        states[step] = state
        for name in ("COMPLETE", "progress.json", "run_config.json", "trainer_state.pt", "adapter_model.safetensors", "adapter_config.json"):
            pin(path / name)
    for rank in (range(4) if last == 4 else ()):
        path = out / f"resume_audit_rank{rank}.json"; proof = read(path); pin(path)
        require(proof["status"] == "PASS" and proof["rank"] == rank and proof["world_size"] == 4
                and proof["checkpoint"] == str(checkpoints[2]) and proof["progress"] == states[2]["progress"]
                and proof["scheduler_last_epoch"] == 2 and proof["reference_complete_sha256"] == reference_sha
                and proof["trainer_state_sha256"] == trainer.sha256_file(checkpoints[2] / "trainer_state.pt")
                and proof["checkpoint_complete_sha256"] == trainer.sha256_file(checkpoints[2] / "COMPLETE"),
                "A rank did not restore the exact epoch1 checkpoint")
        for name, original in (("optimizer", states[2]["optimizer"]), ("scheduler", states[2]["scheduler"]),
                               ("rng", states[2]["rng_by_rank"][rank])):
            digest = trainer.state_digest(original)
            require(proof["expected_" + name + "_sha256"] == proof["loaded_" + name + "_sha256"] == digest,
                    "A rank reset or changed resumed " + name)
    initial = load_file(str(Path(config["init_adapter"]) / "adapter_model.safetensors"), device="cpu")
    previous = initial
    trainable_tensors = None
    for step, path in checkpoints.items():
        values = load_file(str(path / "adapter_model.safetensors"), device="cpu")
        require(set(values) == set(initial) and all(".lora_A." in name or ".lora_B." in name for name in values),
                "Checkpoint contains trainable tensors outside the approved LoRA adapter")
        require(all(torch.isfinite(value).all() for value in values.values()), "Nonfinite adapter weights")
        equal = all(torch.equal(values[name], previous[name]) for name in values)
        require(equal if step == 0 else not equal, "Initial SFT adapter or real optimizer updates were not preserved")
        previous = values; trainable_tensors = len(values)
    require(all(row["trainable_tensors"] == trainable_tensors for row in gradients), "Gradient/adapter tensor count differs")
    datasets = {split: Stage3FreshDataset(config["data"], split) for split in ("train", "validation")}
    identity = trainer.reference_identity(config)
    identity_sha = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    directory = out / "reference"; complete = read(directory / "COMPLETE")
    require(read(directory / "identity.json") == identity and complete["identity_sha256"] == identity_sha,
            "Reference is not bound to new SFT weights, provenance and fresh inputs")
    pin(directory / "identity.json")
    reference_rows = {}
    for split, dataset in datasets.items():
        count = config["n_train" if split == "train" else "n_validation"]
        cache = [None] * count
        require(len(complete["shards"][split]) == 4, "Missing reference rank")
        for rank, part in enumerate(complete["shards"][split]):
            expected_marker = directory / split / f"rank_{rank}/COMPLETE"
            require(directory / part["file"] == expected_marker and pin(expected_marker) == part["sha256"],
                    "Reference rank seal changed")
            marker = read(expected_marker); assigned = list(range(rank, count, 4))
            require(marker["identity_sha256"] == identity_sha and marker["n_records"] == len(assigned)
                    and len(marker["files"]) == 1, "Reference rank coverage differs")
            spec = marker["files"][0]; path = directory / spec["file"]
            require(path == expected_marker.parent / "chunk_00000.jsonl" and pin(path) == spec["sha256"],
                    "Reference probability bytes changed")
            pin(path.with_suffix(".seal.json"))
            for record in trainer.shard_read(path, assigned, dataset, identity_sha):
                dataset[record["index"]]  # independently invoke the bound native row/input verification
                require(cache[record["index"]] is None, "Repeated reference row")
                cache[record["index"]] = record["probabilities"]
        require(all(row is not None for row in cache), "Reference probability coverage incomplete")
        reference_rows[split] = cache
    validation_metrics = []
    for step in range(last + 1):
        stem = out / "evaluations" / f"validation_step{step:08d}"
        metrics = read(stem.with_suffix(".json")); pin(stem.with_suffix(".json"))
        path = Path(str(stem) + "_predictions.jsonl")
        records = [json.loads(line) for line in path.read_text().splitlines()]; pin(path)
        require([row["index"] for row in records] == list(range(16)), "Validation coverage differs")
        for record in records:
            row = datasets["validation"].rows[record["index"]]
            require(record["sample_id"] == row["sample_id"] and record["correct_index"] == row["correct_index"]
                    and record["reference_probabilities"] == reference_rows["validation"][record["index"]],
                    "Validation uses a changed row/GT/reference distribution")
        recomputed = summarize_joint_rl_metrics(records)
        for key, value in recomputed["overall"].items():
            if isinstance(value, (int, float)) and value is not None:
                require(math.isclose(metrics["overall"][key], value, abs_tol=1e-9, rel_tol=1e-9), "Saved validation metric differs: " + key)
        require(math.isfinite(recomputed["overall"]["loss"]), "Nonfinite independently recomputed validation loss")
        validation_metrics.append({"update": step, "loss": recomputed["overall"]["loss"],
                                   "accuracy": recomputed["overall"]["accuracy"]})
    ready = read(out / "EPOCH_READY.json")
    require(ready["progress"] == states[last]["progress"], "Epoch-ready progress differs from final audited checkpoint")
    pin(out / "EPOCH_READY.json")
    before_path = out / "smoke_before_resume_audit.json"
    step2_state = {"optimizer": trainer.state_digest(states[2]["optimizer"]),
                   "scheduler": trainer.state_digest(states[2]["scheduler"]),
                   **{f"rng_rank{rank}": trainer.state_digest(states[2]["rng_by_rank"][rank]) for rank in range(4)}}
    if last == 2:
        stopped = read(out / "STOPPED.json"); pin(out / "STOPPED.json")
        require(stopped["status"] == "stopped" and stopped["progress"] == states[2]["progress"]
                and not (out / "FINISHED.json").exists() and not (out / "epoch2_launch.json").exists(),
                "Before-resume audit requires a clean actual epoch1 stop before second launch")
    else:
        finished = read(out / "FINISHED.json"); pin(out / "FINISHED.json")
        require(finished["status"] == "finished" and finished["progress"] == states[4]["progress"]
                and not (out / "STOPPED.json").exists(), "Final smoke is not exactly two completed epochs with no stale stop marker")
        before = read(before_path); pin(before_path)
        require(before["status"] == "PASS" and before["phase"] == "before_resume"
                and before["audit_code_sha256"] == trainer.sha256_file(__file__)
                and before["step2_state_sha256"] == step2_state
                and before["reference_complete_sha256"] == reference_sha,
                "Before-resume auditor, optimizer/scheduler/RNG or reference changed")
        for path, digest in before["stable_evidence_sha256"].items():
            require(pin(path) == digest, "Before-resume stable evidence changed: " + path)
        log_bytes = (out / "training.jsonl").read_bytes()
        require(hashlib.sha256(log_bytes[:before["training_log_prefix_bytes"]]).hexdigest()
                == before["training_log_prefix_sha256"], "Training log before epoch1 was overwritten")
    require(not list(out.glob("FAILED_rank*.json")), "A smoke rank recorded a failure")
    log_bytes = (out / "training.jsonl").read_bytes()
    mutable = {str(out / name) for name in ("training.jsonl", "EPOCH_READY.json", "STOPPED.json")}
    return {"status": "PASS", "created_at": datetime.now(timezone.utc).isoformat(), "physical_devices": [0, 3, 6, 7],
        "phase": phase, "epoch_boundary_resume_verified": last == 4,
        "optimizer_scheduler_rng_restored_all_four_ranks": last == 4,
        "reference_probability_files_and_identity_unchanged_across_resume": last == 4,
        "reference_complete_sha256": reference_sha, "reference_initialization": config["initialization_policy"],
        "native_reference_rows_verified": {"train": 96, "validation": 16}, "actual_updates": list(range(1, last + 1)),
        "exact_epoch_coverage_no_repeated_or_missing_questions": True, "questions_seen": last * 48,
        "global_batch": 48, "micro_max_rows": 12, "reward_weight": .7, "ce_weight": .3, "kl_weight": .001,
        "adapter_only_nonzero_finite_gradients": True, "initial_weights_equal_new_sft_final": True,
        "native_validation_metrics_recomputed": validation_metrics, "source_sha256": config["source_sha256"],
        "evidence_sha256": evidence, "audit_code_sha256": trainer.sha256_file(__file__),
        "stable_evidence_sha256": {path: digest for path, digest in evidence.items() if path not in mutable},
        "training_log_prefix_bytes": len(log_bytes), "training_log_prefix_sha256": hashlib.sha256(log_bytes).hexdigest(),
        "step2_state_sha256": step2_state,
        "before_resume_audit_sha256": trainer.sha256_file(before_path) if last == 4 else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=trainer.SMOKE_RUN)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--phase", choices=("before_resume", "after_resume"), default="after_resume")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("CPU-only audit requires CUDA_VISIBLE_DEVICES=''")
    result = audit(args.run, args.phase)
    destination = args.run / ("smoke_before_resume_audit.json" if args.phase == "before_resume" else "smoke_audit.json")
    if not args.verify_only:
        if destination.exists():
            prior = read(destination)
            require({k: v for k, v in prior.items() if k != "created_at"}
                    == {k: v for k, v in result.items() if k != "created_at"}, "Existing smoke audit differs; refusing overwrite")
        else:
            trainer.atomic_json(destination, result)
    print(json.dumps({"status": result["status"], "audit": str(destination),
                      "epoch_boundary_resume_verified": result["epoch_boundary_resume_verified"], "updates": result["actual_updates"]}))


if __name__ == "__main__":
    main()
