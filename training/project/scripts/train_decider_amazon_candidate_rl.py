#!/usr/bin/env python3
"""Amazon SASRec-candidate RL: 50000 nominal next-item choices, two exact epochs.

The KL reference is the immutable initialization policy, evaluated once without
training/dropout. Candidate inputs preserve complete item options and the most recent full
history interactions under the native 10000-token limit.
Exact reward, CE and KL weights are 0.7, 0.3 and 0.001. Initialization and the immutable KL reference are the joint-SFT first-epoch step4375 adapter.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timedelta
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "vendor/decider")]
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from amazon_candidate_resources import (
    PHYSICAL_DEVICES, WORLD_SIZE, validate_runtime_devices,
)
from decider.model import collate
from decider_usersim.runtime import (
    LORA_TARGETS, StopRequest, atomic_json, audit_adapter_gradients, capture_rng,
    configure_gradient_checkpointing, epoch_order, global_batches, load_decision_model,
    microbatches, question_loss_weight, restore_rng, sha256_file, validate_item,
    validate_progress, write_training_state,
)
from decider_usersim.movielens_stage2 import fresh_optimizer, fresh_progress, verify_loaded_adapter

STAGE = "amazon_sasrec_nominal_candidate_exact_reward50k_v1"
JOINT_RUN = ROOT / "runs/decider_joint_sft210k_then_rl50k_20261007"
SFT_RUN = JOINT_RUN / "sft"
CAMPAIGN_RUN = ROOT / "runs/decider_amazon_sasrec_rl50k_20261011"
PRODUCTION_RUN = CAMPAIGN_RUN / "rl"
SMOKE_RUN = CAMPAIGN_RUN / "smoke_rl"
FRESH_DATA = ROOT / "data/processed/decider_amazon_sasrec_candidates_20261011/native"
SFT_DATA = ROOT / "data/processed/decider_joint_stage1_stage2_210k_20261007"
SFT_DATA_SHA256 = "d904c494c78c76832ea4ac993cb3224cae1955906a8c8e31299698d8f3416f12"
SFT_STAGE = "joint_sft_stage1_stage2_native210k"
SFT_DATA_SCHEMA = "joint_sft_stage1_stage2_native_v1"
RUNTIME_CONTROLS = {"resume", "prepare_only", "prepare_reference", "stop_after_epoch"}
STAT_NAMES = ("loss", "expected_reward", "greedy_reward", "reference_expected_reward", "reward_gain",
              "ce", "kl", "entropy", "normalized_entropy", "mean_confidence", "accuracy",
              "advantage_variance", "reference_agreement", "expected_regret", "reward_loss",
              "weighted_reward_loss", "weighted_ce_loss", "weighted_kl_loss", "ordinal_distance",
              "expected_ordinal_distance")
SOURCES = ("scripts/train_decider_amazon_candidate_rl.py", "src/decider_usersim/amazon_candidate_data.py",
           "scripts/amazon_candidate_resources.py",
           "src/decider_usersim/joint_rl_objective.py", "src/decider_usersim/runtime.py",
           "src/decider_usersim/data.py", "src/decider_usersim/movielens_stage2.py",
           "scripts/evaluate_decider_joint_epoch_ood.py",
           "vendor/decider/decider/model.py", "vendor/decider/decider/prompt.py")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "data", "out", "init-adapter"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--model-lock", default=str(ROOT / "configs/decider_model_lock.json"))
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--global-batch", type=int, default=48)
    p.add_argument("--max-length", type=int, default=10000)
    p.add_argument("--micro-max-rows", type=int, default=12)
    p.add_argument("--micro-max-tokens", type=int, default=100480)
    p.add_argument("--eval-micro-max-rows", type=int, default=12)
    p.add_argument("--eval-micro-max-tokens", type=int, default=100480)
    p.add_argument("--gradient-checkpointing", choices=("on", "off"), default="on")
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=0, help="0 = ceil(updates_per_epoch/5)")
    p.add_argument("--save-every", type=int, default=0, help="0 = ceil(updates_per_epoch/5)")
    p.add_argument("--seed", type=int, default=20261011)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--resume", help="latest, auto (reference-only recovery allowed), or same-run checkpoint")
    p.add_argument("--prepare-only", action="store_true", help="CPU-only full input/base/adapter integrity check")
    p.add_argument("--prepare-reference", action="store_true", help="Seal reference/baseline then exit before updates")
    p.add_argument("--stop-after-epoch", type=int, choices=(0, 1, 2), default=0,
                   help="Stop after completed epoch N, retaining optimizer/RNG; runtime-only, 0 disables")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--max-updates", type=int, default=0)
    p.add_argument("--train-limit", type=int, default=0)
    p.add_argument("--validation-limit", type=int, default=0)
    a = p.parse_args(argv)
    if a.smoke:
        a.train_limit = a.train_limit or 96
        a.validation_limit = a.validation_limit or 48
        if a.train_limit != 96 or a.validation_limit < 18 or a.global_batch != 48:
            p.error("Candidate smoke needs 96 train questions, batch48, and at least 18 validation questions")
    if a.epochs != 2 or a.max_length != 10000:
        p.error("Amazon candidate RL is exactly 2 epochs with a 10000-token maximum")
    if min(a.global_batch, a.micro_max_rows, a.micro_max_tokens, a.eval_micro_max_rows,
           a.eval_micro_max_tokens, a.log_every) < 1 or not math.isfinite(a.lr) or a.lr <= 0:
        p.error("Batch limits, log interval and LR must be positive")
    if min(a.warmup, a.eval_every, a.save_every, a.max_updates, a.train_limit, a.validation_limit) < 0:
        p.error("Intervals and subset limits must be nonnegative")
    if min(a.micro_max_tokens, a.eval_micro_max_tokens) < 10048:
        p.error("Microbatch budgets must fit a maximum native sequence padded to 10048")
    if not a.smoke and (a.max_updates or a.train_limit or a.validation_limit):
        p.error("Subset/early-stop settings require --smoke")
    if not a.smoke and (a.global_batch != 48 or a.micro_max_rows != 12 or a.eval_micro_max_rows != 12
            or a.micro_max_tokens != 100480 or a.eval_micro_max_tokens != 100480
            or a.lr != 1e-6 or a.warmup != 50 or a.gradient_checkpointing != "on"
            or a.eval_every not in (0, 209) or a.save_every not in (0, 209)):
        p.error("Production Amazon candidate RL requires the approved batch48/micro12/LR1e-6/warmup50/209-step recipe")
    return a


def frozen_config(saved, current):
    if saved != current:
        bad = sorted(k for k in set(saved) | set(current) if saved.get(k) != current.get(k))
        raise ValueError("Amazon-candidate-RL resume provenance/configuration differs: " + ", ".join(bad))


def interval_due(progress, interval):
    """Measure intervals within each epoch; epoch endpoints are always included."""
    if interval < 1:
        raise ValueError("Checkpoint/evaluation interval must be positive")
    return bool(progress["update"] > 0 and (progress["epoch_endpoint"] or (
        progress["next_batch"] > 0 and progress["next_batch"] % interval == 0)))


def reference_ready(progress, stop_requested):
    return bool(not stop_requested and progress["update"] == 0 and progress["last_eval_step"] == 0)


def epoch_pause_due(progress, requested_epoch):
    """Runtime-only boundary control; an already reached boundary never trains past it."""
    if not requested_epoch:
        return False
    if progress["epoch"] > requested_epoch:
        raise ValueError("Requested epoch boundary has already been passed")
    return bool(progress["update"] > 0 and progress["epoch"] == requested_epoch
                and progress["next_batch"] == 0 and progress["epoch_endpoint"])


def checked_json(path):
    return json.loads(Path(path).read_text())


def state_digest(value):
    """Stable CPU digest of optimizer/scheduler/RNG trees, independent of device."""
    digest = hashlib.sha256()
    def visit(item):
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(b"tensor" + str(tensor.dtype).encode() + repr(tuple(tensor.shape)).encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, np.ndarray):
            digest.update(b"ndarray" + str(item.dtype).encode() + repr(item.shape).encode() + item.tobytes())
        elif isinstance(item, dict):
            digest.update(b"dict")
            for key in sorted(item, key=lambda key: (type(key).__name__, repr(key))):
                visit(key); visit(item[key])
        elif isinstance(item, (tuple, list)):
            digest.update(type(item).__name__.encode() + str(len(item)).encode())
            for child in item: visit(child)
        elif item is None or isinstance(item, (bool, int, float, str)):
            digest.update(type(item).__name__.encode() + repr(item).encode() + b";")
        else:
            raise TypeError("Unsupported state fingerprint type: " + type(item).__name__)
    visit(value)
    return digest.hexdigest()


def verify_joint_sft_initialization(args, model_path, base_hashes):
    """Bind the exact first-epoch joint-CE adapter; reset optimizer/progress.

    The completed parent planned two SFT epochs, but this transfer deliberately
    uses the first epoch. Parent FINISHED must prove the complete source run;
    it must not be mistaken for this checkpoint's own progress. The same
    evidence is rechecked on resume, so the fixed reference cannot drift.
    """
    init = Path(args.init_adapter).resolve()
    parent = init.parent.parent
    smoke = False
    expected = {"step": 4375, "questions_seen": 210000, "n_train": 210000,
                "n_validation": 4000, "updates_per_epoch": 4375}
    if parent != SFT_RUN.resolve() or init != parent / "checkpoints/step_00004375":
        raise ValueError("Initialization must be the joint-SFT first-epoch step4375 checkpoint")
    required = ("COMPLETE", "adapter_model.safetensors", "adapter_config.json", "run_config.json", "progress.json")
    if any(not (init / name).is_file() for name in required):
        raise ValueError("Initialization requires the COMPLETE joint-SFT first-epoch checkpoint")
    identity = {name: sha256_file(init / name) for name in required}
    seal, config, progress = (checked_json(init / name) for name in ("COMPLETE", "run_config.json", "progress.json"))
    if (seal.get("adapter_sha256") != identity["adapter_model.safetensors"]
            or seal.get("run_config_sha256") != identity["run_config.json"]):
        raise ValueError("Joint-SFT initialization checkpoint seal mismatch")
    required_config = {"stage": SFT_STAGE, "smoke": smoke, "initialization": "original_unrl_v8_fresh_lora",
        "initial_adapter": None, "optimizer_initialization": "fresh", "objective": "native_option_CE_only",
        "adaptation": "lora_only", "all_parameters_trainable": False, "initial_base_equivalent": True,
        "lora_r": 16, "lora_alpha": 32, "lora_dropout": .05,
        "epochs": 2, "global_batch": 48, "world_size": 4,
        "n_train": expected["n_train"], "n_validation": expected["n_validation"],
        "updates_per_epoch": expected["updates_per_epoch"], "total_updates": 8750}
    if any(key not in config or type(config[key]) is not type(value) or config[key] != value
           for key, value in required_config.items()):
        raise ValueError("Joint-SFT initialization stage/fresh-base/CE recipe provenance differs")
    if (progress.get("update") != expected["step"] or progress.get("epoch") != 1
            or progress.get("questions_seen") != expected["questions_seen"]
            or progress.get("next_batch") != 0 or progress.get("epoch_endpoint") is not True
            or progress.get("last_eval_step") != expected["step"]):
        raise ValueError("Joint-SFT initialization is not the saved/evaluated first-epoch endpoint")
    validate_progress(progress, expected["n_train"], 48, 2)
    evidence = {}
    def pin(path):
        path = Path(path)
        evidence[str(path.resolve())] = sha256_file(path)
    parent_config = checked_json(parent / "run_config.json")
    finished = checked_json(parent / "FINISHED.json")
    final = finished.get("progress", {})
    if (parent_config != config or Path(config.get("out", "")).resolve() != parent
            or finished.get("status") != "finished"
            or final.get("update") != 8750 or final.get("epoch") != 2
            or final.get("questions_seen") != 420000 or final.get("next_batch") != 0
            or final.get("epoch_endpoint") is not True
            or Path(finished.get("checkpoint", "")).resolve() != parent / "checkpoints/step_00008750"):
        raise ValueError("Joint-SFT parent FINISHED/config does not prove the complete source training run")
    pin(parent / "run_config.json"); pin(parent / "FINISHED.json")
    sft_data = Path(config.get("data", "")).resolve()
    if sft_data != SFT_DATA.resolve() or config.get("data_sha256") != SFT_DATA_SHA256:
        raise ValueError("Joint-SFT initialization data differs from the pinned new joint210k corpus")
    manifest = checked_json(sft_data / "manifest.json")
    if (sha256_file(sft_data / "manifest.json") != SFT_DATA_SHA256
            or checked_json(sft_data / "COMPLETE").get("manifest_sha256") != SFT_DATA_SHA256
            or manifest.get("schema") != SFT_DATA_SCHEMA
            or manifest.get("domain_counts") != {"kuaisar": 100000, "movielens": 100000, "mmlu": 10000}
            or manifest["splits"]["train"]["n_questions"] != 210000
            or manifest["splits"]["validation"]["n_questions"] != 4000):
        raise ValueError("Joint-SFT initialization dataset seal/schema/counts differ")
    for name in ("manifest.json", "COMPLETE", "data_audit.json"):
        pin(sft_data / name)
    if (evidence[str((sft_data / "data_audit.json").resolve())] != manifest["data_audit_sha256"]
            or checked_json(sft_data / "data_audit.json").get("status") != "PASS"):
        raise ValueError("Joint-SFT initialization data audit changed or did not pass")
    for spec in manifest["splits"].values():
        path = (sft_data / spec["file"]).resolve()
        if not path.is_relative_to(sft_data) or sha256_file(path) != spec["sha256"]:
            raise ValueError("Joint-SFT initialization data selection changed")
        pin(path)
    sources = config.get("source_sha256", {})
    if not {"scripts/train_decider_joint_sft.py", "src/decider_usersim/joint_sft_data.py"} <= set(sources):
        raise ValueError("Joint-SFT initialization is missing required source provenance")
    for name, digest in sources.items():
        source, snapshot = (ROOT / name).resolve(), (parent / "provenance" / name).resolve()
        if (not source.is_relative_to(ROOT) or not snapshot.is_relative_to(parent / "provenance")
                or sha256_file(source) != digest or sha256_file(snapshot) != digest):
            raise ValueError("Joint-SFT initialization source/provenance snapshot changed: " + name)
        pin(source); pin(snapshot)
    identity_expected = {"path": str(model_path), "config_sha256": base_hashes["config.json"],
        "decider_config.json_sha256": base_hashes["decider_config.json"],
        "model_lock_sha256": sha256_file(args.model_lock)}
    if (any(config.get("model_identity", {}).get(k) != v for k, v in identity_expected.items())
            or Path(config.get("model", "")).resolve() != model_path
            or Path(config.get("model_lock", "")).resolve() != Path(args.model_lock).resolve()
            or config.get("model_lock_sha256") != identity_expected["model_lock_sha256"]
            or config.get("base_files_sha256") != base_hashes):
        raise ValueError("Joint-SFT initialization belongs to a different fresh base model identity")
    proof = checked_json(parent / "initialization_proof.json")
    required_proof = {"initialization": "original_unrl_v8_fresh_lora", "initial_adapter": None,
                     "zero_lora_b_verified": True, "optimizer_state_empty": True, "scheduler_last_epoch": 0,
                     "old_adapter_loaded": False, "old_optimizer_loaded": False}
    if (any(key not in proof or type(proof[key]) is not type(value) or proof[key] != value
            for key, value in required_proof.items())
            or proof.get("base_files_sha256") != base_hashes
            or proof.get("model_identity") != config["model_identity"]):
        raise ValueError("Joint-SFT initialization proof does not establish fresh original-base LoRA")
    pin(parent / "initialization_proof.json")
    from evaluate_decider_joint_epoch_ood import adapter_header
    header = adapter_header(init, checked_json(model_path / "config.json"))
    if header["n_tensors"] != 372 or header["rank"] != 16:
        raise ValueError("Expected all 372 r16 LoRA tensors in the initialization checkpoint")
    policy = {"stage": SFT_STAGE, "step": expected["step"], "epochs": 1,
              "questions_seen": expected["questions_seen"], "smoke": smoke,
              "label": "joint-SFT first-epoch step4375",
              "source_run": str(parent), "source_data_sha256": SFT_DATA_SHA256,
              "fresh_base": True, "adapter_header": header, "transfer": "adapter_weights_only",
              "optimizer_initialization": "fresh", "source_optimizer_loaded": False,
              "source_progress_loaded": False, "source_rng_loaded": False,
              "provenance_evidence_sha256": evidence}
    return identity, policy, config


def train_mode_without_dropout(model):
    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.modules.dropout._DropoutNd):
            module.eval()


def prepare(args, full_hashes=True):
    from decider_usersim.amazon_candidate_data import (
        AmazonCandidateDataset, AmazonCandidateSubset, smoke_indices, verify_amazon_candidate_dataset,
    )
    data = Path(args.data).resolve()
    if data != FRESH_DATA.resolve():
        raise ValueError("Amazon candidate RL requires its dedicated audited native candidate dataset")
    expected_output = SMOKE_RUN if args.smoke else PRODUCTION_RUN
    if Path(args.out).resolve() != expected_output.resolve():
        raise ValueError("Amazon candidate RL output must be its dedicated new production/smoke directory")
    audit = verify_amazon_candidate_dataset(data, full_hashes=full_hashes)
    train, validation = AmazonCandidateDataset(data, "train"), AmazonCandidateDataset(data, "validation")
    smoke_selection = None
    if args.smoke:
        train_indices = smoke_indices(train.rows, args.train_limit, args.seed)
        val_indices = smoke_indices(validation.rows, args.validation_limit, args.seed + 1)
        train = AmazonCandidateSubset(train, train_indices)
        validation = AmazonCandidateSubset(validation, val_indices)
        smoke_selection = {"policy": "all18_domain_K_cells_and_longest_inputs; eachK_gold_positions_when_capacity_permits",
                           "train_source_indices": train_indices, "validation_source_indices": val_indices,
                           "train_sample_ids": [row["sample_id"] for row in train.rows],
                           "validation_sample_ids": [row["sample_id"] for row in validation.rows]}
    n_train = min(len(train), args.train_limit) if args.train_limit else len(train)
    n_val = min(len(validation), args.validation_limit) if args.validation_limit else len(validation)
    if not n_train or not n_val or (not args.smoke and n_train != 50000):
        raise ValueError("Expected 50000 balanced nominal candidate choices and held-out validation")
    model_path, init = Path(args.model).resolve(), Path(args.init_adapter).resolve()
    lock = json.loads(Path(args.model_lock).read_text())
    if (lock.get("repo_id"), lock.get("tag"), lock.get("rl_stage_applied")) != ("Mapika/decider-2b", "v8", False):
        raise ValueError("Base must be pinned un-RL Decider 2B v8")
    if Path(lock["model_path"]).resolve() != model_path:
        raise ValueError("Base path differs from frozen model lock")
    names = {name for name in lock["files"] if name.endswith(".safetensors")}
    names.update(("config.json", "decider_config.json", "tokenizer.json", "tokenizer_config.json"))
    base_hashes = {}
    for name in sorted(names):
        path, expected = model_path / name, lock["files"][name]
        if path.stat().st_size != expected["bytes"] or (full_hashes and sha256_file(path) != expected["sha256"]):
            raise ValueError("Base integrity mismatch: " + name)
        base_hashes[name] = expected["sha256"]
    for name, expected in train.manifest["tokenizer_files_sha256"].items():
        path = (model_path / name).resolve()
        if not path.is_relative_to(model_path) or sha256_file(path) != expected:
            raise ValueError("Fresh training data tokenizer differs from the pinned model: " + name)
    identity, approved, old_config = verify_joint_sft_initialization(args, model_path, base_hashes)
    adapter = json.loads((init / "adapter_config.json").read_text())
    if (adapter.get("peft_type") != "LORA" or adapter.get("r") != 16 or adapter.get("lora_alpha") != 32
            or set(adapter.get("target_modules", [])) != set(LORA_TARGETS) or adapter.get("bias") != "none"
            or adapter.get("modules_to_save") is not None):
        raise ValueError("Initialization LoRA structure differs from the approved r16 alpha32 adapter")
    per_epoch = math.ceil(n_train / args.global_batch)
    config = {k: v for k, v in vars(args).items() if k not in RUNTIME_CONTROLS}
    for key in ("model", "data", "out", "init_adapter", "model_lock"):
        config[key] = str(Path(config[key]).resolve())
    config.update(stage=STAGE, n_train=n_train, n_validation=n_val, updates_per_epoch=per_epoch,
                  total_updates=per_epoch * args.epochs, world_size=WORLD_SIZE,
                  data_sha256=sha256_file(data / "manifest.json"),
                  init_adapter_identity=identity, initialization_policy=approved, base_files_sha256=base_hashes,
                  init_provenance_evidence_sha256=approved["provenance_evidence_sha256"],
                  model_identity=old_config["model_identity"], model_lock_sha256=sha256_file(args.model_lock),
                  source_sha256={name: sha256_file(ROOT / name) for name in SOURCES},
                  packages={name: importlib.metadata.version(name) for name in
                            ("torch", "transformers", "peft", "numpy", "safetensors")},
                  eval_every=args.eval_every or math.ceil(per_epoch / 5), save_every=args.save_every or math.ceil(per_epoch / 5),
                  objective="-0.7*p_GT + 0.3*CE + 0.001*KL(p||fixed_sft_epoch1_step4375)",
                  reward_weight=.7, ce_weight=.3, kl_weight=.001, reward_range=[0, 1],
                  advantage_whitening=False, temperature=1.0, precision="bf16", adaptation="lora_only",
                  lora_r=16, lora_alpha=32, stored_lora_dropout=adapter.get("lora_dropout"),
                  training_dropout="disabled", weight_decay=0., betas=[.9, .95], gradient_clip=1.,
                  physical_devices=list(PHYSICAL_DEVICES),
                  per_rank_questions_per_full_update=args.global_batch // WORLD_SIZE,
                  gradient_accumulation="question-weighted microbatches; one optimizer update per global batch",
                  reference_policy="fixed " + approved["label"] + "; exact native option probabilities; float64 cache",
                  reference_adapter=str(init), reference_adapter_identity=identity,
                  nominal_exact_match_reward=True, ordered=False,
                  minimum_visible_history=train.manifest["min_history_count"],
                  training_data_origin="three new Amazon domains; pre-target frozen SASRec candidate retrieval",
                  candidate_option_counts=list(range(5, 11)), candidate_shuffle="frozen before reference generation",
                  smoke_selection=smoke_selection,
                  reference_shard_rows=256, baseline_before_updates=True,
                  validation_policy=train.manifest["validation_policy"], training_domain_counts=train.manifest["domain_counts"])
    return train, validation, audit, config


def reference_identity(config):
    return {key: config[key] for key in ("stage", "data_sha256", "init_adapter_identity", "base_files_sha256",
            "init_provenance_evidence_sha256", "source_sha256", "n_train", "n_validation", "world_size", "physical_devices", "precision", "temperature",
            "eval_micro_max_rows", "eval_micro_max_tokens", "reference_shard_rows", "seed", "smoke_selection", "packages")}


def reference_record(index, row, probabilities):
    return {"index": int(index), "sample_id": str(row["sample_id"]),
            "student_input_sha256": row["student_input_sha256"],
            "probabilities": [float(p) for p in probabilities]}


def validate_reference_records(records, expected_indices, dataset):
    if [item.get("index") for item in records] != list(expected_indices):
        raise ValueError("Reference shard coverage/order mismatch")
    for record in records:
        row = dataset.rows[record["index"]]
        probs = np.asarray(record["probabilities"], dtype=np.float64)
        if (record.get("sample_id") != str(row["sample_id"])
                or record.get("student_input_sha256") != row["student_input_sha256"]
                or probs.shape != (int(row["n_options"]),) or not np.isfinite(probs).all()
                or np.any(probs <= 0) or abs(float(probs.sum()) - 1.) > 1e-10):
            raise ValueError("Reference probability/row identity mismatch")


def shard_read(path, expected_indices, dataset, identity_sha):
    seal = json.loads(path.with_suffix(".seal.json").read_text())
    if seal != {"file_sha256": sha256_file(path), "identity_sha256": identity_sha}:
        raise ValueError("Reference shard seal mismatch")
    records = [json.loads(line) for line in path.read_text().splitlines()]
    validate_reference_records(records, expected_indices, dataset)
    return records


def shard_write(path, records, identity_sha):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".jsonl.tmp")
    with temporary.open("w") as h:
        for record in records:
            h.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        h.flush(); os.fsync(h.fileno())
    os.replace(temporary, path)
    atomic_json(path.with_suffix(".seal.json"), {"file_sha256": sha256_file(path), "identity_sha256": identity_sha})


def make_batch(dataset, indices, model, device, max_length):
    items = [dataset[i] for i in indices]
    for index, item in zip(indices, items):
        validate_item(item)
        row = dataset.rows[index]
        if (len(item["ids"]) > max_length or item["golds"] != [row["correct_index"]]
                or item["nopts"] != [row["n_options"]]):
            raise ValueError("Native item differs from selected Amazon-candidate-RL row")
    batch = collate(items, model.tok.pad_token_id)
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    return items, batch


def reference_tensor(cache, indices, width, device):
    result = torch.zeros((len(indices), width), dtype=torch.float64, device=device)
    for position, index in enumerate(indices):
        values = cache[index]
        result[position, :len(values)] = torch.tensor(values, dtype=torch.float64, device=device)
    return result


def load_or_prepare_reference(model, datasets, config, output, rank, world, device, request, log, allow_generate):
    if world != config["world_size"] or not 0 <= rank < world:
        raise ValueError("Reference rank partition differs from the sealed runtime configuration")
    directory = output / "reference"
    previous_complete = checked_json(directory / "COMPLETE") if not allow_generate else None
    identity = reference_identity(config)
    identity_text = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    identity_sha = hashlib.sha256(identity_text.encode()).hexdigest()
    if rank == 0:
        directory.mkdir(exist_ok=True)
        if (directory / "identity.json").exists():
            if json.loads((directory / "identity.json").read_text()) != identity:
                raise ValueError("Frozen reference identity changed")
        else:
            atomic_json(directory / "identity.json", identity)
    if world > 1:
        dist.barrier()
    rng = capture_rng(); model.eval()
    for split, dataset in datasets.items():
        size = config["n_train" if split == "train" else "n_validation"]
        assigned = list(range(rank, size, world))
        part_dir = directory / split / f"rank_{rank}"
        part_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        for start in range(0, len(assigned), config["reference_shard_rows"]):
            if request.requested():
                raise InterruptedError("Reference generation stopped safely; sealed shards retained")
            indices = assigned[start:start + config["reference_shard_rows"]]
            path = part_dir / f"chunk_{start // config['reference_shard_rows']:05d}.jsonl"
            if path.exists() and path.with_suffix(".seal.json").exists():
                shard_read(path, indices, dataset, identity_sha)
            else:
                if not allow_generate:
                    raise ValueError("Student resume requires a fully sealed frozen reference")
                # An unsealed shard from a crash is safely recomputed from the pinned reference.
                records = []
                with torch.inference_mode():
                    for group in microbatches(indices, dataset.lengths, config["eval_micro_max_rows"], config["eval_micro_max_tokens"]):
                        if request.requested():
                            raise InterruptedError("Reference generation stopped safely; sealed shards retained")
                        _, batch = make_batch(dataset, group, model, device, config["max_length"])
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            logits = model(batch)
                        for j, index in enumerate(group):
                            k = dataset.rows[index]["n_options"]
                            probs = torch.softmax(logits[j, :k].double(), dim=-1).cpu().tolist()
                            records.append(reference_record(index, dataset.rows[index], probs))
                records.sort(key=lambda r: r["index"])
                validate_reference_records(records, indices, dataset)
                shard_write(path, records, identity_sha)
            paths.append({"file": str(path.relative_to(directory)), "sha256": sha256_file(path)})
            log("reference_progress", split=split, rank=rank, local_completed=min(start + len(indices), len(assigned)),
                local_total=len(assigned), global_total=size)
        atomic_json(part_dir / "COMPLETE", {"identity_sha256": identity_sha, "n_records": len(assigned), "files": paths})
    if world > 1:
        dist.barrier()
    caches = {}
    sealed = {}
    for split, dataset in datasets.items():
        size = config["n_train" if split == "train" else "n_validation"]
        cache = [None] * size
        sealed[split] = []
        for part_rank in range(world):
            part_dir = directory / split / f"rank_{part_rank}"
            marker = json.loads((part_dir / "COMPLETE").read_text())
            assigned = list(range(part_rank, size, world))
            if marker["identity_sha256"] != identity_sha or marker["n_records"] != len(assigned):
                raise ValueError("Reference completion shard identity/count changed")
            expected_files = math.ceil(len(assigned) / config["reference_shard_rows"])
            if len(marker["files"]) != expected_files:
                raise ValueError("Reference shard manifest coverage changed")
            for chunk, spec in enumerate(marker["files"]):
                expected_path = part_dir / f"chunk_{chunk:05d}.jsonl"
                path = directory / spec["file"]
                if path != expected_path or sha256_file(path) != spec["sha256"]:
                    raise ValueError("Frozen reference shard changed")
                indices = assigned[chunk * config["reference_shard_rows"]:(chunk + 1) * config["reference_shard_rows"]]
                for record in shard_read(path, indices, dataset, identity_sha):
                    if cache[record["index"]] is not None:
                        raise ValueError("Duplicate frozen reference row")
                    cache[record["index"]] = record["probabilities"]
            sealed[split].append({"file": str((part_dir / "COMPLETE").relative_to(directory)),
                                  "sha256": sha256_file(part_dir / "COMPLETE")})
        if any(row is None for row in cache):
            raise ValueError("Incomplete frozen reference coverage")
        caches[split] = cache
    complete = {"identity_sha256": identity_sha, "shards": sealed}
    if previous_complete is not None and complete != previous_complete:
        raise ValueError("Frozen reference shard inventory changed during student resume")
    if rank == 0:
        atomic_json(directory / "COMPLETE", complete)
    restore_rng(rng)
    return caches


def save_checkpoint(model, optimizer, scheduler, progress, config, rng_states, output):
    directory = output / "checkpoints"; directory.mkdir(exist_ok=True)
    target = directory / f"step_{progress['update']:08d}"
    if target.exists():
        if not (target / "COMPLETE").exists():
            raise ValueError("Cannot overwrite incomplete checkpoint")
        validate_checkpoint(target, output, config)
        write_training_state(target, optimizer, scheduler, progress, config, rng_states)
        seal_checkpoint(target, output)
        return target
    temporary = directory / (target.name + f".tmp.{os.getpid()}"); temporary.mkdir()
    model.lm.save_pretrained(temporary, safe_serialization=True, save_embedding_layers=False)
    model.tok.save_pretrained(temporary)
    decider_config = json.loads((Path(config["model"]) / "decider_config.json").read_text())
    decider_config.update(temperature=1., temperature_schema_first=1., isolated_levels=False,
                          adapted=True, adaptation=STAGE, training_stage=STAGE,
                          base_model_local=config["model"], base_model_identity=config["model_identity"], max_training_length=10000)
    atomic_json(temporary / "decider_config.json", decider_config)
    atomic_json(temporary / "run_config.json", config)
    write_training_state(temporary, optimizer, scheduler, progress, config, rng_states)
    seal_checkpoint(temporary, output)
    os.replace(temporary, target)
    return target


def seal_checkpoint(path, output):
    seal = {key: sha256_file(path / name) for name, key in (
        ("adapter_model.safetensors", "adapter_sha256"), ("run_config.json", "run_config_sha256"),
        ("trainer_state.pt", "trainer_state_sha256"), ("progress.json", "progress_sha256"))}
    seal["reference_complete_sha256"] = sha256_file(output / "reference/COMPLETE")
    atomic_json(path / "COMPLETE", seal)


def validate_checkpoint(path, output, config):
    if path.parent != output / "checkpoints":
        raise ValueError("Resume checkpoint belongs to another run")
    seal = json.loads((path / "COMPLETE").read_text())
    for name, key in (("adapter_model.safetensors", "adapter_sha256"), ("run_config.json", "run_config_sha256"),
                      ("trainer_state.pt", "trainer_state_sha256"), ("progress.json", "progress_sha256")):
        if sha256_file(path / name) != seal[key]:
            raise ValueError("Amazon-candidate-RL checkpoint seal mismatch")
    if sha256_file(output / "reference/COMPLETE") != seal.get("reference_complete_sha256"):
        raise ValueError("Amazon-candidate-RL fixed reference cache changed since checkpoint")
    frozen_config(json.loads((path / "run_config.json").read_text()), config)


def prediction_record(index, row, probabilities, reference):
    record = {"index": index, **{key: row[key] for key in
              ("sample_id", "domain", "action", "n_options", "correct_index", "ordered")},
              "probabilities": probabilities, "reference_probabilities": reference}
    if row.get("option_values") is not None:
        record["option_values"] = row["option_values"]
    return record


def main(argv=None):
    args = parse_args(argv)
    rank, world, local = (int(os.environ.get(k, d)) for k, d in (("RANK", "0"), ("WORLD_SIZE", "1"), ("LOCAL_RANK", "0")))
    train, validation, audit, config = prepare(args, full_hashes=rank == 0)
    if args.prepare_only:
        print(json.dumps({"status": "PASS", "config": config, "data_audit": audit}, ensure_ascii=False), flush=True)
        return
    from decider_usersim.joint_rl_objective import joint_rl_loss, summarize_joint_rl_metrics
    if (Path(args.out) / "FINISHED.json").exists():
        raise ValueError("Amazon-candidate-RL run is already finished; it must not be trained or rewritten again")
    validate_runtime_devices(world, os.environ.get("CUDA_VISIBLE_DEVICES"), rank, local)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; --prepare-only is the CPU path")
    torch.cuda.set_device(local); device = torch.device("cuda", local)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 GPU required")
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(hours=12))
    output = Path(args.out).resolve()
    for key in ("model", "data", "init_adapter"):
        protected = Path(config[key])
        if output == protected or protected in output.parents:
            raise ValueError("Run output must be outside immutable model/data/init directories")
    output.mkdir(parents=True, exist_ok=True)
    request = StopRequest(output / "control.json")
    signal.signal(signal.SIGTERM, request.signal); signal.signal(signal.SIGINT, request.signal)
    if request.requested():
        raise ValueError("Active stop request; explicitly clear it to resume")
    log_handle = (output / "training.jsonl").open("a", buffering=1) if rank == 0 else None
    progress = fresh_progress()
    def log(event, **values):
        if rank == 0:
            value = {"time": datetime.now().astimezone().isoformat(timespec="seconds"), "pid": os.getpid(), "event": event, **values}
            line = json.dumps(value, ensure_ascii=False, allow_nan=False)
            print(line, flush=True); log_handle.write(line + "\n")
            atomic_json(output / "status.json", {**value, "progress": progress})
    def stopped():
        flag = torch.tensor(int(request.requested()), device=device)
        if world > 1:
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        return bool(flag.item())
    resume = None
    if (output / "run_config.json").exists():
        if not args.resume:
            raise ValueError("Existing run requires --resume auto/latest/path")
        frozen_config(json.loads((output / "run_config.json").read_text()), config)
        pointer = output / "latest_checkpoint.txt"
        if args.resume == "auto" and not pointer.exists():
            resume = None
        else:
            resume = Path(pointer.read_text().strip()) if args.resume in ("auto", "latest") else Path(args.resume).resolve()
            validate_checkpoint(resume, output, config)
    elif args.resume:
        raise ValueError("Cannot resume absent run configuration")
    if rank == 0:
        atomic_json(output / "run_config.json", config)
        atomic_json(output / "data_audit.json", audit)
        for name in SOURCES:
            target = output / "provenance" / name; target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, target)
        for name in ("STOPPED.json", "EPOCH_READY.json"):
            (output / name).unlink(missing_ok=True)
    random.seed(args.seed + rank); np.random.seed(args.seed + rank); torch.manual_seed(args.seed + rank)
    log("loading_model", adapter=str(resume or args.init_adapter), world_size=world)
    model, loading = load_decision_model(args.model, str(resume or args.init_adapter))
    loading.update(verify_loaded_adapter(model, resume or args.init_adapter))
    if loading["adapter_tensors_exactly_verified"] != 372:
        raise ValueError("Loaded candidate-RL adapter must contain exactly all 372 LoRA tensors")
    configure_gradient_checkpointing(model, args.gradient_checkpointing)
    model.to(device)
    if rank == 0:
        atomic_json(output / "loading_info.json", loading)
    total_parameters = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log("model_loaded", total_parameters=total_parameters, trainable_parameters=trainable,
        frozen_parameters=total_parameters - trainable, physical_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
    caches = load_or_prepare_reference(model, {"train": train, "validation": validation}, config, output,
                                       rank, world, device, request, log, allow_generate=resume is None)
    optimizer, scheduler, progress = fresh_optimizer(model, args.lr, args.warmup, config["total_updates"])
    if not resume:
        if optimizer.state or scheduler.last_epoch != 0 or progress["update"] != 0 or progress["questions_seen"] != 0:
            raise ValueError("New candidate RL must transfer weights only and initialize optimizer/scheduler/progress freshly")
        if rank == 0:
            atomic_json(output / "initialization_proof.json", {
                "initialization": "joint_sft_epoch1_step4375_adapter_weights_only",
                "initial_adapter": str(Path(args.init_adapter).resolve()),
                "initial_adapter_identity": config["init_adapter_identity"],
                "adapter_tensors_exactly_verified": loading["adapter_tensors_exactly_verified"],
                "base_files_sha256": config["base_files_sha256"], "model_identity": config["model_identity"],
                "source_optimizer_loaded": False, "source_scheduler_loaded": False,
                "source_progress_loaded": False, "source_rng_loaded": False,
                "optimizer_state_empty": True, "scheduler_last_epoch": 0,
                "student_update": 0, "questions_seen": 0,
                "world_size": world, "physical_devices": list(PHYSICAL_DEVICES),
                "reference_complete_sha256": sha256_file(output / "reference/COMPLETE")})
    rank_rng = None
    resume_proof = None
    if resume:
        saved = torch.load(resume / "trainer_state.pt", map_location="cpu", weights_only=False)
        frozen_config(saved["config"], config)
        progress = dict(saved["progress"])
        validate_progress(progress, config["n_train"], args.global_batch, args.epochs)
        if len(saved["rng_by_rank"]) != world:
            raise ValueError("Resume world/RNG coverage mismatch")
        resume_proof = {"rank": rank, "world_size": world, "physical_devices": list(PHYSICAL_DEVICES), "checkpoint": str(resume),
            "checkpoint_complete_sha256": sha256_file(resume / "COMPLETE"),
            "trainer_state_sha256": sha256_file(resume / "trainer_state.pt"),
            "progress": progress, "expected_optimizer_sha256": state_digest(saved["optimizer"]),
            "expected_scheduler_sha256": state_digest(saved["scheduler"]),
            "expected_rng_sha256": state_digest(saved["rng_by_rank"][rank]),
            "reference_complete_sha256": sha256_file(output / "reference/COMPLETE")}
        optimizer.load_state_dict(saved["optimizer"]); scheduler.load_state_dict(saved["scheduler"])
        if scheduler.last_epoch != progress["update"]:
            raise ValueError("Scheduler and progress mismatch")
        rank_rng = saved["rng_by_rank"][rank]; del saved
    ddp = DistributedDataParallel(model, device_ids=[local], broadcast_buffers=False) if world > 1 else model
    if rank_rng is not None:
        restore_rng(rank_rng)
        resume_proof.update(loaded_optimizer_sha256=state_digest(optimizer.state_dict()),
                            loaded_scheduler_sha256=state_digest(scheduler.state_dict()),
                            loaded_rng_sha256=state_digest(capture_rng()), scheduler_last_epoch=scheduler.last_epoch)
        if any(resume_proof["expected_" + name + "_sha256"] != resume_proof["loaded_" + name + "_sha256"]
               for name in ("optimizer", "scheduler", "rng")):
            raise ValueError("Resumed optimizer/scheduler/RNG differs from the sealed checkpoint")
        atomic_json(output / f"resume_audit_rank{rank}.json", {"status": "PASS", **resume_proof})
    def checkpoint(reason):
        rng = capture_rng(); states = [None] * world if rank == 0 else None
        if world > 1:
            dist.gather_object(rng, states, dst=0)
        else:
            states = [rng]
        if rank == 0:
            if len(states) != config["world_size"] or any(state is None for state in states):
                raise ValueError("Checkpoint requires complete sealed-world per-rank RNG coverage")
            path = save_checkpoint(model, optimizer, scheduler, progress, config, states, output)
            temporary = output / "latest_checkpoint.txt.tmp"; temporary.write_text(str(path) + "\n")
            os.replace(temporary, output / "latest_checkpoint.txt")
            if progress["best_step"] == progress["update"]:
                (output / "best_checkpoint.txt").write_text(str(path) + "\n")
            log("checkpoint", update=progress["update"], reason=reason, path=str(path))
        if world > 1:
            dist.barrier()
        restore_rng(rng)
    def mark(status, reason):
        if rank == 0:
            pointer = output / "latest_checkpoint.txt"
            atomic_json(output / (status + ".json"), {"status": status.lower(), "reason": reason,
                "progress": progress, "checkpoint": pointer.read_text().strip() if pointer.exists() else None,
                "time": datetime.now().astimezone().isoformat(timespec="seconds")})
    def mark_epoch_boundary():
        if (not progress["epoch_endpoint"] or progress["next_batch"] != 0
                or progress["last_eval_step"] != progress["update"]):
            raise ValueError("Epoch-ready requires a saved completed-epoch validation")
        mark("EPOCH_READY", "completed_epoch_evaluated_and_checkpointed")
        if progress["epoch"] < args.epochs:
            mark("STOPPED", "requested_epoch_boundary_ready_for_ood")
        log("epoch_ready", progress=progress)
    def evaluate(baseline=False):
        rng = capture_rng(); begin = time.monotonic(); model.eval(); records = []
        indices = list(range(rank, config["n_validation"], world))
        log("evaluation_start", update=progress["update"], baseline=baseline, n_validation=config["n_validation"])
        with torch.inference_mode():
            for group in microbatches(indices, validation.lengths, args.eval_micro_max_rows, args.eval_micro_max_tokens):
                if request.requested():
                    break
                if baseline:
                    probabilities = [caches["validation"][i] for i in group]
                else:
                    _, batch = make_batch(validation, group, model, device, args.max_length)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = model(batch)
                    probabilities = [torch.softmax(logits[j, :validation.rows[index]["n_options"]].double(), -1).cpu().tolist()
                                     for j, index in enumerate(group)]
                records.extend(prediction_record(i, validation.rows[i], p, caches["validation"][i]) for i, p in zip(group, probabilities))
        if stopped():
            train_mode_without_dropout(model); restore_rng(rng)
            log("evaluation_interrupted", update=progress["update"])
            return False
        gathered = [None] * world if rank == 0 else None
        if world > 1:
            dist.gather_object(records, gathered, dst=0)
        else:
            gathered = [records]
        state = [None]
        if rank == 0:
            records = sorted((r for part in gathered for r in part), key=lambda r: r["index"])
            if [r["index"] for r in records] != list(range(config["n_validation"])):
                raise ValueError("Validation coverage incomplete or duplicated")
            metrics = summarize_joint_rl_metrics(records)
            metrics.update(update=progress["update"], baseline=baseline, split="validation", stage=STAGE,
                           data_sha256=config["data_sha256"], elapsed_s=time.monotonic() - begin,
                           nominal_candidate_choices=True, smoke=args.smoke)
            directory = output / "evaluations"; directory.mkdir(exist_ok=True)
            stem = f"validation_step{progress['update']:08d}"
            file = directory / (stem + "_predictions.jsonl"); tmp = file.with_suffix(".jsonl.tmp")
            with tmp.open("w") as h:
                for r in records:
                    h.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
            os.replace(tmp, file)
            atomic_json(directory / (stem + ".json"), metrics)
            with (output / "eval_metrics.jsonl").open("a") as h:
                h.write(json.dumps(metrics, ensure_ascii=False, allow_nan=False) + "\n")
            overall = metrics["overall"]
            nll = overall.get("ce", overall.get("nll"))
            if nll is None:
                raise ValueError("Metric summarizer omitted CE/NLL")
            improved = progress["best_nll"] is None or nll < progress["best_nll"]
            state[0] = {"nll": nll, "improved": improved}
            log("evaluation_complete", update=progress["update"], baseline=baseline, overall=overall,
                by_domain=metrics["by_domain"], path=str(directory / (stem + ".json")))
        if world > 1:
            dist.broadcast_object_list(state, src=0)
        progress["last_eval_step"] = progress["update"]
        if state[0]["improved"]:
            progress["best_nll"] = state[0]["nll"]; progress["best_step"] = progress["update"]
        train_mode_without_dropout(model); restore_rng(rng)
        return state[0]["improved"]
    train_mode_without_dropout(model)
    if not resume:
        checkpoint("approved_initialization_fresh_optimizer")
    if progress["last_eval_step"] is None:
        evaluate(baseline=progress["update"] == 0)
        checkpoint("baseline_before_training")
    elif progress["last_eval_step"] != progress["update"] and interval_due(progress, config["eval_every"]):
        evaluate(); checkpoint("pending_evaluation")
    if stopped():
        checkpoint("stopped_before_training")
        mark("STOPPED", "stop_requested_before_training_or_reference_ready")
        return
    if args.prepare_reference:
        if not reference_ready(progress, request.requested()):
            raise ValueError("Reference-ready marker requires completed step-zero validation and no stop request")
        mark("REFERENCE_READY", "frozen_reference_and_baseline_ready_no_updates")
        return
    if epoch_pause_due(progress, args.stop_after_epoch) and progress["epoch"] < args.epochs:
        mark_epoch_boundary()
        return
    keys = sorted({f"{row['domain']}/{row['action']}" for row in train.rows[:config["n_train"]]})
    first_backward = True
    log("training_start", progress=progress, total_updates=config["total_updates"], effective_batch=args.global_batch,
        world_size=world, physical_devices=config["physical_devices"],
        per_rank_questions_per_full_update=config["per_rank_questions_per_full_update"],
        micro_max_rows=args.micro_max_rows, gradient_accumulation=config["gradient_accumulation"])
    for epoch in range(progress["epoch"], args.epochs):
        start_batch = progress["next_batch"] if epoch == progress["epoch"] else 0
        for batch_number, global_indices in global_batches(epoch_order(config["n_train"], args.seed, epoch), args.global_batch, start_batch):
            if stopped() or (args.max_updates and progress["update"] >= args.max_updates):
                checkpoint("stop_requested"); mark("STOPPED", "stop_requested_or_smoke_limit"); return
            begin = time.monotonic(); optimizer.zero_grad(set_to_none=True)
            groups = list(microbatches(global_indices[rank::world], train.lengths, args.micro_max_rows, args.micro_max_tokens))
            dummy = not groups
            if dummy:
                groups = [[global_indices[0]]]
            sums = torch.zeros(len(STAT_NAMES) + 3, dtype=torch.float64, device=device)
            grouped = torch.zeros((len(keys), len(STAT_NAMES) + 1), dtype=torch.float64, device=device)
            for number, group in enumerate(groups):
                items, batch = make_batch(train, group, model, device, args.max_length)
                ordered = torch.tensor([train.rows[i]["ordered"] for i in group], device=device, dtype=torch.bool)
                sync = nullcontext() if number == len(groups) - 1 or world == 1 else ddp.no_sync()
                with sync:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = ddp(batch)
                    reference = reference_tensor(caches["train"], group, logits.shape[-1], device)
                    loss, stats = joint_rl_loss(logits, batch["golds"], batch["nopts"], ordered, reference)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite objective; update refused")
                    if progress["update"] == 0 and float(stats["kl"].mean()) > .02:
                        raise ValueError("Step-zero policy/reference KL unexpectedly large")
                    count = 0 if dummy else len(group)
                    (loss * question_loss_weight(count, len(global_indices), world)).backward()
                if not dummy:
                    values = torch.stack([stats[k].double() for k in STAT_NAMES], dim=1)
                    sums[:len(STAT_NAMES)] += values.sum(0)
                    sums[-3:] += torch.tensor([len(group), sum(len(it["ids"]) for it in items), batch["input_ids"].numel()], device=device)
                    for j, i in enumerate(group):
                        key = keys.index(f"{train.rows[i]['domain']}/{train.rows[i]['action']}")
                        grouped[key, :-1] += values[j]; grouped[key, -1] += 1
            if world > 1:
                dist.all_reduce(sums); dist.all_reduce(grouped)
            if int(sums[-3]) != len(global_indices):
                raise ValueError("Distributed exact-question accounting mismatch")
            if first_backward:
                log("first_backward_validation", update=progress["update"] + 1, **audit_adapter_gradients(model))
                first_backward = False
            grad_norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1., error_if_nonfinite=True)
            used_lr = optimizer.param_groups[0]["lr"]
            optimizer.step(); scheduler.step()
            progress["update"] += 1; progress["questions_seen"] += len(global_indices); progress["tokens_seen"] += int(sums[-2])
            endpoint = batch_number + 1 == config["updates_per_epoch"]
            progress.update(epoch=epoch + 1 if endpoint else epoch, next_batch=0 if endpoint else batch_number + 1, epoch_endpoint=endpoint)
            if progress["update"] <= 2 or progress["update"] % args.log_every == 0 or endpoint:
                memory = torch.tensor([torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device)], device=device, dtype=torch.float64)
                if world > 1:
                    dist.all_reduce(memory, op=dist.ReduceOp.MAX)
                by_action = {key: {"n": int(grouped[j, -1]), **{name: float(grouped[j, k] / grouped[j, -1]) for k, name in enumerate(STAT_NAMES)}}
                             for j, key in enumerate(keys) if grouped[j, -1] > 0}
                log("train", update=progress["update"], total_updates=config["total_updates"], epoch=epoch,
                    fraction_epochs=progress["questions_seen"] / config["n_train"], statistics_scope="single_update",
                    **{key: float(sums[j] / sums[-3]) for j, key in enumerate(STAT_NAMES)},
                    grad_norm=float(grad_norm), lr=used_lr, questions=int(sums[-3]), actual_tokens=int(sums[-2]),
                    padded_tokens=int(sums[-1]), elapsed_s=time.monotonic() - begin,
                    peak_gpu_memory_gb=float(memory[0]) / 1e9, peak_gpu_reserved_gb=float(memory[1]) / 1e9,
                    by_action=by_action, **({"global_indices": list(global_indices)} if args.smoke else {}))
            should_stop = stopped() or bool(args.max_updates and progress["update"] >= args.max_updates)
            should_eval = not should_stop and interval_due(progress, config["eval_every"])
            improved = evaluate() if should_eval else False
            should_stop = should_stop or stopped()
            if improved or should_stop or interval_due(progress, config["save_every"]):
                checkpoint("epoch_end" if endpoint else "stop" if should_stop else "best" if improved else "interval")
            if should_stop:
                mark("STOPPED", "stop_requested_or_smoke_limit"); return
            if epoch_pause_due(progress, args.stop_after_epoch) and progress["epoch"] < args.epochs:
                mark_epoch_boundary()
                return
    if progress["questions_seen"] != args.epochs * config["n_train"] or progress["update"] != config["total_updates"]:
        raise ValueError("Final exact-two-epoch accounting failed")
    checkpoint("finished"); mark("FINISHED", "exactly_two_amazon_candidate_rl_epochs_complete")
    mark_epoch_boundary()
    log("completed", progress=progress)


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        if isinstance(error, SystemExit) and not dist.is_initialized():
            raise
        detail = traceback.format_exc(); print(detail, file=sys.stderr, flush=True)
        try:
            parser = argparse.ArgumentParser(add_help=False); parser.add_argument("--out")
            args, _ = parser.parse_known_args()
            if args.out and Path(args.out).resolve() in (PRODUCTION_RUN.resolve(), SMOKE_RUN.resolve()):
                rank = int(os.environ.get("RANK", "0"))
                atomic_json(Path(args.out) / f"FAILED_rank{rank}.json", {"status": "failed", "rank": rank,
                    "pid": os.getpid(), "time": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "exception_type": type(error).__name__, "exception": str(error), "traceback": detail})
        except BaseException:
            traceback.print_exc()
        sys.stdout.flush(); sys.stderr.flush(); os._exit(1)
    else:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
