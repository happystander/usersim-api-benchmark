#!/usr/bin/env python3
"""Read actual four-rank fresh SFT checkpoints before/after an epoch-barrier resume."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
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
from decider_usersim.runtime import atomic_json, sha256_file
from decider_usersim.joint_sft_data import JointSFTDataset

spec = importlib.util.spec_from_file_location("joint_sft_smoke_audited", ROOT / "scripts/train_decider_joint_sft.py")
trainer = importlib.util.module_from_spec(spec); spec.loader.exec_module(trainer)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def checkpoint(run, step, config):
    path = run / "checkpoints" / f"step_{step:08d}"
    trainer.validate_checkpoint(path, run, config)
    state = torch.load(path / "trainer_state.pt", map_location="cpu", weights_only=False)
    require(state["config"] == config and state["progress"] == read(path / "progress.json"), "Checkpoint metadata differs")
    progress = state["progress"]
    require((progress["update"], progress["epoch"], progress["next_batch"], progress["questions_seen"], progress["last_eval_step"])
            == (step, step // 2, step % 2, step * 48, step), "Checkpoint progress/validation coverage differs")
    require(state["scheduler"]["last_epoch"] == step and len(state["rng_by_rank"]) == 4, "Scheduler or four-rank RNG count differs")
    optimizer = state["optimizer"]["state"]
    require(len(optimizer) == (372 if step else 0), "Optimizer tensor coverage differs")
    for item in optimizer.values():
        require(float(item["step"]) == step, "Optimizer step counter differs")
        require(all(torch.isfinite(t).all() for t in item.values() if torch.is_tensor(t)), "Nonfinite optimizer tensor")
    adapter = load_file(str(path / "adapter_model.safetensors"), device="cpu")
    require(len(adapter) == 372 and all(torch.isfinite(t).all() for t in adapter.values()), "Invalid LoRA tensor coverage/values")
    return state, adapter


def audit(run, phase):
    run = Path(run).resolve(); config = read(run / "run_config.json")
    expected = {"stage": trainer.STAGE, "smoke": True, "n_train": 96, "n_validation": 16,
                "epochs": 2, "global_batch": 48, "world_size": 4, "max_length": 10000,
                "micro_max_rows": 12, "micro_max_tokens": 100480, "max_updates": 0,
                "eval_micro_max_rows": 12, "eval_micro_max_tokens": 120576,
                "updates_per_epoch": 2, "total_updates": 4, "eval_every": 1,
                "save_every": 1, "physical_devices": [0, 3, 6, 7], "lora_r": 16,
                "lora_alpha": 32, "lora_dropout": .05, "lr": 1e-5, "warmup": 150,
                "initial_adapter": None, "initial_base_equivalent": True,
                "initialization": "original_unrl_v8_fresh_lora", "optimizer_initialization": "fresh",
                "objective": "native_option_CE_only", "training_dropout": "enabled_lora_0.05"}
    for name, value in expected.items():
        require(config.get(name) == value, "Unexpected smoke configuration: " + name)
    require(not set(trainer.CONTROL_ARGUMENTS) & config.keys(), "Operational stop/resume arguments leaked into frozen configuration")
    for name, digest in config["source_sha256"].items():
        require(sha256_file(ROOT / name) == digest == sha256_file(run / "provenance" / name), "Frozen source changed: " + name)
    require(not list(run.glob("FAILED_rank*.json")), "At least one smoke rank failed")
    require(read(run / "epoch1_exit.json")["returncode"] == 0, "First smoke torchrun failed")
    command = read(run / "epoch1_launch.json")["command"]
    require("--nproc_per_node=4" in command or "--nproc-per-node=4" in command
            or any(command[i] in ("--nproc_per_node", "--nproc-per-node") and command[i + 1] == "4"
                   for i in range(len(command) - 1)), "Launcher was not four-rank torchrun")
    proof = read(run / "initialization_proof.json")
    for name in ("zero_lora_b_verified", "optimizer_state_empty"):
        require(proof[name] is True, "Fresh initialization proof failed: " + name)
    require(proof["old_adapter_loaded"] is False and proof["old_optimizer_loaded"] is False
            and proof["initial_adapter"] is None and proof["scheduler_last_epoch"] == 0, "Fresh initialization reused prior state")
    require(proof["model_identity"] == config["model_identity"] and proof["base_files_sha256"] == config["base_files_sha256"], "Base identity proof differs")
    for name, digest in config["base_files_sha256"].items():
        require(sha256_file(Path(config["model"]) / name) == digest, "Original v8 base file changed: " + name)
    last = 2 if phase == "before_resume" else 4
    states, adapters = {}, {}
    for step in range(last + 1):
        states[step], adapters[step] = checkpoint(run, step, config)
    baseline = adapters[0]; names_a = [name for name in baseline if ".lora_A." in name]
    names_b = [name for name in baseline if ".lora_B." in name]
    require(len(names_a) == len(names_b) == 186, "Unexpected LoRA A/B coverage")
    require(all(torch.count_nonzero(baseline[name]) == 0 for name in names_b), "Fresh step0 contains nonzero LoRA B")
    require(all(torch.count_nonzero(baseline[name]) > 0 for name in names_a), "Fresh step0 LoRA A was not initialized")
    require(all(torch.equal(baseline[name], adapters[1][name]) for name in baseline), "Warmup step1 lr0 changed parameters")
    require(all(torch.equal(baseline[name], adapters[2][name]) for name in names_a), "Fresh initial zero-B should leave A unchanged for first two updates")
    changed_a = sum(not torch.equal(baseline[name], adapters[last][name]) for name in names_a)
    changed_b = sum(not torch.equal(baseline[name], adapters[last][name]) for name in names_b)
    require(changed_b == 186 and (last == 2 or changed_a == 186), "Expected LoRA parameters did not change")
    events = [json.loads(line) for line in (run / "training.jsonl").read_text().splitlines()]
    loaded = [row for row in events if row["event"] == "model_loaded"]
    require(len(loaded) == (1 if last == 2 else 2), "Unexpected number of model initializations")
    require(all(row["physical_devices"] == "0,3,6,7" and row["trainable_parameters"] > 0 and row["frozen_parameters"] > 0 for row in loaded), "Model rank/device or LoRA-only evidence differs")
    require(loaded[0]["resume"] is False and (last == 2 or loaded[1]["resume"] is True), "Initialization/resume order differs")
    gradients = [row for row in events if row["event"] == "first_backward_validation"]
    require(len(gradients) == (1 if last == 2 else 2), "Missing gradient audit")
    for i, row in enumerate(gradients):
        require(row["trainable_tensors"] == row["gradient_tensors"] == 372 and row["frozen_gradient_tensors"] == 0,
                "Gradient coverage or frozen base differs")
        require(row["nonzero_gradient_tensors"] == (186 if i == 0 else 372), "Fresh zero-B/resumed adapter gradient pattern differs")
    logs = [row for row in events if row["event"] == "train"]
    require([row["update"] for row in logs] == list(range(1, last + 1)), "Training updates are missing, skipped or repeated")
    require(all(row["questions"] == 48 and row["total_updates"] == 4 for row in logs), "Global question count differs")
    require(all(math.isfinite(row[key]) and row[key] >= 0 for row in logs for key in ("loss", "ce", "grad_norm", "lr")), "Nonfinite/negative CE, gradient norm or learning rate")
    require(all(row["loss"] == row["ce"] for row in logs), "Loss is not plain CE")
    train = JointSFTDataset(config["data"], "train"); validation = JointSFTDataset(config["data"], "validation")
    require(sha256_file(Path(config["data"]) / "manifest.json") == config["data_sha256"], "Native data manifest changed")
    schedules, observed_microbatches = {}, []
    for epoch in range(last // 2):
        order = trainer.epoch_order(96, config["seed"], epoch)
        require(sorted(order) == list(range(96)), "Epoch is not an exact permutation")
        schedules[str(epoch)] = trainer.state_fingerprint(list(map(int, order)))
        for number, indices in trainer.global_batches(order, 48):
            row = logs[epoch * 2 + number]
            expected_classes = Counter((train.rows[i]["domain"], train.rows[i]["action"], train.rows[i]["correct_index"]) for i in indices)
            actual_classes = Counter({(c["domain"], c["action"], c["class_index"]): c["support"]
                                      for metric in row["by_action"].values() for c in metric["per_class"] if c["support"]})
            require(actual_classes == expected_classes, "Observed batch class support disagrees with deterministic non-repeating order")
            require(row["actual_tokens"] == sum(len(train[i]["ids"]) for i in indices), "Observed token count differs from original native batch")
            padded_total = 0
            for rank in range(4):
                for group in trainer.microbatches(indices[rank::4], train.lengths, config["micro_max_rows"], config["micro_max_tokens"]):
                    padded_length = 64 * math.ceil(max(int(train.lengths[i]) for i in group) / 64)
                    padded_tokens = len(group) * padded_length; padded_total += padded_tokens
                    require(len(group) <= 12 and padded_tokens <= 100480, "Training microbatch exceeds configured budget")
                    observed_microbatches.append({"update": epoch * 2 + number + 1, "rank": rank,
                                                 "rows": len(group), "padded_length": padded_length,
                                                 "padded_tokens": padded_tokens})
            require(row["padded_tokens"] == padded_total, "Observed padding differs from native collate/microbatch allocation")
    metrics = []
    metric_lines = [json.loads(line) for line in (run / "eval_metrics.jsonl").read_text().splitlines()]
    require([row["update"] for row in metric_lines] == list(range(last + 1)), "Validation was skipped or duplicated")
    for step in range(last + 1):
        stem = run / "evaluations" / f"validation_step{step:08d}"
        predictions = [json.loads(line) for line in Path(str(stem) + "_predictions.jsonl").read_text().splitlines()]
        require([r["index"] for r in predictions] == list(range(16)), "Heldout predictions are not complete")
        for row in predictions:
            native = validation.rows[row["index"]]
            require(all(row[key] == native[key] for key in ("sample_id", "student_input_sha256", "correct_index", "domain", "action", "n_options")), "Heldout input/GT provenance changed")
            logits = np.asarray(row["logits"], dtype=np.float64)
            logp = logits - logits.max(); logp -= np.log(np.exp(logp).sum())
            require(np.allclose(np.exp(logp), row["probabilities"], atol=1e-10, rtol=1e-10)
                    and math.isclose(-logp[row["correct_index"]], row["nll"], abs_tol=1e-10), "Validation probability/NLL differs from logits")
        computed = trainer.summarize_ce_predictions(predictions); saved = read(str(stem) + ".json")
        require(all(saved[key] == value for key, value in computed.items()), "Saved metrics disagree with predictions")
        metrics.append({"update": step, "overall": saved["overall"], "by_domain": saved["by_domain"], "by_action": saved["by_action"]})
    before_file = run / "smoke_before_resume_audit.json"
    step2 = states[2]
    step2_fingerprints = {key: trainer.state_fingerprint(step2[key]) for key in ("optimizer", "scheduler", "progress", "rng_by_rank")}
    epoch_ready = read(run / "EPOCH_READY.json")
    require(epoch_ready["progress"] == states[last]["progress"] and Path(epoch_ready["checkpoint"]) == run / "checkpoints" / f"step_{last:08d}", "EPOCH_READY disagrees with complete checkpoint")
    if phase == "before_resume":
        require(not (run / "FINISHED.json").exists() and read(run / "STOPPED.json")["reason"] == "requested_epoch_boundary"
                and read(run / "STOPPED.json")["progress"] == states[2]["progress"], "Epoch1 did not stop at a validated safe barrier")
        resume_proof = None
    else:
        require(read(run / "epoch2_exit.json")["returncode"] == 0, "Resumed smoke torchrun failed")
        before = read(before_file)
        require(before["status"] == "PASS" and before["step2_state_sha256"] == step2_fingerprints, "Epoch1 state changed after resume")
        require(before["source_sha256"] == config["source_sha256"], "Source changed between smoke phases")
        require(not (run / "STOPPED.json").exists(), "Final completion incorrectly retains STOPPED")
        finished = read(run / "FINISHED.json")
        require(finished["progress"] == states[4]["progress"] and finished["checkpoint"] == epoch_ready["checkpoint"], "FINISHED differs from completed epoch2")
        proofs = [row for row in events if row["event"] == "resume_state_exactly_verified"]
        require(len(proofs) == 1 and proofs[0]["progress"] == states[2]["progress"], "Missing or wrong initial resume proof")
        resume_proof = proofs[0]
        require(resume_proof["trainer_state_sha256"] == sha256_file(run / "checkpoints/step_00000002/trainer_state.pt"), "Resume loaded different trainer state bytes")
        require([row["rank"] for row in resume_proof["ranks"]] == [0, 1, 2, 3], "Resume proof is not four-rank")
        for row in resume_proof["ranks"]:
            expected_state = {"optimizer": step2_fingerprints["optimizer"], "scheduler": step2_fingerprints["scheduler"],
                              "rng": trainer.state_fingerprint(step2["rng_by_rank"][row["rank"]])}
            require(row["local_rank"] == row["rank"] and row["state_sha256"] == expected_state, "Actual restored rank state differs from saved epoch1")
    return {"status": "PASS", "phase": phase, "run": str(run), "checked_at": datetime.now(timezone.utc).isoformat(),
            "physical_devices": [0, 3, 6, 7], "source_sha256": config["source_sha256"], "data_sha256": config["data_sha256"],
            "run_config_sha256": sha256_file(run / "run_config.json"), "epoch_boundary_resume_verified": phase == "after_resume",
            "original_unrl_v8_fresh_zero_lora_verified": True, "original_base_files_verified": True,
            "old_adapter_or_optimizer_reused": False, "step2_state_sha256": step2_fingerprints,
            "initialization_proof": proof, "resume_proof": resume_proof, "final_progress": states[last]["progress"],
            "final_adapter_sha256": sha256_file(run / "checkpoints" / f"step_{last:08d}" / "adapter_model.safetensors"),
            "lora_A_changed_tensors": changed_a, "lora_B_changed_tensors": changed_b, "gradient_audits": gradients,
            "epoch_permutation_sha256": schedules, "batch_order_verification": "Exact epoch cursors, sequential updates, original-native token totals and per-task class support match deterministic permutations",
            "questions_seen": states[last]["progress"]["questions_seen"], "train_metrics": logs, "validation_metrics": metrics,
            "token_coverage": {"actual_sequence_min": int(min(train.lengths[:96])),
                               "actual_sequence_max": int(max(train.lengths[:96])),
                               "actual_tokens_processed": sum(row["actual_tokens"] for row in logs),
                               "padded_tokens_processed": sum(row["padded_tokens"] for row in logs),
                               "max_microbatch_padded_tokens": max(row["padded_tokens"] for row in observed_microbatches),
                               "max_microbatch_rows": max(row["rows"] for row in observed_microbatches),
                               "microbatches": observed_microbatches},
            "peak_gpu_memory_gb": max(row["peak_gpu_memory_gb"] for row in logs),
            "peak_gpu_reserved_gb": max(row["peak_gpu_reserved_gb"] for row in logs),
            "auditor_sha256": sha256_file(__file__),
            "before_resume_audit_sha256": sha256_file(before_file) if phase == "after_resume" else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--phase", choices=("before_resume", "after_resume"), required=True)
    args = parser.parse_args()
    result = audit(args.run, args.phase)
    path = Path(args.run) / ("smoke_before_resume_audit.json" if args.phase == "before_resume" else "smoke_audit.json")
    atomic_json(path, result)
    print(json.dumps({"status": "PASS", "path": str(path), "sha256": sha256_file(path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
