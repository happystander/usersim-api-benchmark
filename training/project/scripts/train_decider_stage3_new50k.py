#!/usr/bin/env python3
"""Fresh-data Stage3: 50,000 additional balanced questions, two exact epochs.

The KL reference is the immutable initialization policy, evaluated once without
training/dropout. Recommendation training inputs retain strictly more than 50
visible historical interactions. Existing dataset selections are not reused.
The inherited exact reward, CE and KL weights are 0.6, 0.4 and 0.001.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timedelta
import hashlib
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
from decider.model import collate
from decider_usersim.runtime import (
    LORA_TARGETS, StopRequest, atomic_json, audit_adapter_gradients, capture_rng,
    configure_gradient_checkpointing, epoch_order, global_batches, load_decision_model,
    microbatches, question_loss_weight, restore_rng, sha256_file, validate_item,
    validate_progress, write_training_state,
)
from decider_usersim.movielens_stage2 import fresh_optimizer, fresh_progress, verify_loaded_adapter

STAGE = "stage3_exact_expected_reward_fresh50k_histgt50"
APPROVED_INITIALIZATIONS = {
    "4b78f64c67ccf18e80bef736a79c519e272c4272091fc39e36d1bf3894cf1377": {
        "stage": "movielens32m_enriched_stage2", "step": 6250, "epochs": 2,
        "questions_seen": 200000, "label": "Stage2 final step6250"},
}
STAT_NAMES = ("loss", "expected_reward", "greedy_reward", "reference_expected_reward", "reward_gain",
              "ce", "kl", "entropy", "normalized_entropy", "mean_confidence", "accuracy",
              "advantage_variance", "reference_agreement", "expected_regret", "reward_loss",
              "weighted_reward_loss", "weighted_ce_loss", "weighted_kl_loss", "ordinal_distance",
              "expected_ordinal_distance")
SOURCES = ("scripts/train_decider_stage3_new50k.py", "src/decider_usersim/stage3_new50k_data.py",
           "src/decider_usersim/stage3_data.py",
           "src/decider_usersim/stage3_objective.py", "src/decider_usersim/runtime.py",
           "src/decider_usersim/data.py", "src/decider_usersim/movielens_stage2.py",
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
    p.add_argument("--micro-max-tokens", type=int, default=120576)
    p.add_argument("--eval-micro-max-rows", type=int, default=16)
    p.add_argument("--eval-micro-max-tokens", type=int, default=160768)
    p.add_argument("--gradient-checkpointing", choices=("on", "off"), default="on")
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=0, help="0 = ceil(updates_per_epoch/5)")
    p.add_argument("--save-every", type=int, default=0, help="0 = ceil(updates_per_epoch/5)")
    p.add_argument("--seed", type=int, default=20261006)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--resume", help="latest, auto (reference-only recovery allowed), or same-run checkpoint")
    p.add_argument("--prepare-only", action="store_true", help="CPU-only full input/base/adapter integrity check")
    p.add_argument("--prepare-reference", action="store_true", help="Seal reference/baseline then exit before updates")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--max-updates", type=int, default=0)
    p.add_argument("--train-limit", type=int, default=0)
    p.add_argument("--validation-limit", type=int, default=0)
    a = p.parse_args(argv)
    if a.epochs != 2 or a.max_length != 10000:
        p.error("Fresh-data Stage 3 is exactly 2 epochs with a 10000-token maximum")
    if min(a.global_batch, a.micro_max_rows, a.micro_max_tokens, a.eval_micro_max_rows,
           a.eval_micro_max_tokens, a.log_every) < 1 or not math.isfinite(a.lr) or a.lr <= 0:
        p.error("Batch limits, log interval and LR must be positive")
    if min(a.warmup, a.eval_every, a.save_every, a.max_updates, a.train_limit, a.validation_limit) < 0:
        p.error("Intervals and subset limits must be nonnegative")
    if min(a.micro_max_tokens, a.eval_micro_max_tokens) < 10048:
        p.error("Microbatch budgets must fit a maximum native sequence padded to 10048")
    if not a.smoke and (a.max_updates or a.train_limit or a.validation_limit):
        p.error("Subset/early-stop settings require --smoke")
    return a


def frozen_config(saved, current):
    if saved != current:
        bad = sorted(k for k in set(saved) | set(current) if saved.get(k) != current.get(k))
        raise ValueError("Stage-3 resume provenance/configuration differs: " + ", ".join(bad))


def interval_due(progress, interval):
    """Measure intervals within each epoch; epoch endpoints are always included."""
    if interval < 1:
        raise ValueError("Checkpoint/evaluation interval must be positive")
    return bool(progress["update"] > 0 and (progress["epoch_endpoint"] or (
        progress["next_batch"] > 0 and progress["next_batch"] % interval == 0)))


def reference_ready(progress, stop_requested):
    return bool(not stop_requested and progress["update"] == 0 and progress["last_eval_step"] == 0)


def train_mode_without_dropout(model):
    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.modules.dropout._DropoutNd):
            module.eval()


def prepare(args, full_hashes=True):
    from decider_usersim.stage3_new50k_data import Stage3FreshDataset, verify_stage3_fresh_dataset
    data = Path(args.data).resolve()
    audit = verify_stage3_fresh_dataset(data, full_hashes=full_hashes)
    train, validation = Stage3FreshDataset(data, "train"), Stage3FreshDataset(data, "validation")
    n_train = min(len(train), args.train_limit) if args.train_limit else len(train)
    n_val = min(len(validation), args.validation_limit) if args.validation_limit else len(validation)
    if not n_train or not n_val or (not args.smoke and n_train != 50000):
        raise ValueError("Expected 50000 fresh balanced training questions and nonempty held-out validation")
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
    required = ("COMPLETE", "adapter_model.safetensors", "adapter_config.json", "run_config.json", "progress.json")
    if any(not (init / name).is_file() for name in required):
        raise ValueError("Initialization requires a COMPLETE approved adapter checkpoint")
    identity = {name: sha256_file(init / name) for name in required}
    approved = APPROVED_INITIALIZATIONS.get(identity["adapter_model.safetensors"])
    if approved is None:
        raise ValueError("Initialization adapter is not one of the audited approved weights")
    old_config = json.loads((init / "run_config.json").read_text())
    old_progress = json.loads((init / "progress.json").read_text())
    adapter = json.loads((init / "adapter_config.json").read_text())
    if (old_config.get("stage") != approved["stage"] or old_config.get("smoke") is not False
            or old_progress.get("update") != approved["step"] or old_progress.get("epoch") != approved["epochs"]
            or old_progress.get("questions_seen") != approved["questions_seen"]):
        raise ValueError("Initialization does not match the approved completed production checkpoint")
    model_identity = old_config.get("model_identity", {})
    if (Path(model_identity.get("path", "")).resolve() != model_path
            or model_identity.get("config_sha256") != base_hashes["config.json"]
            or model_identity.get("decider_config.json_sha256") != base_hashes["decider_config.json"]
            or model_identity.get("model_lock_sha256") != sha256_file(args.model_lock)):
        raise ValueError("Initialization belongs to a different base model identity")
    if (adapter.get("peft_type") != "LORA" or adapter.get("r") != 16 or adapter.get("lora_alpha") != 32
            or set(adapter.get("target_modules", [])) != set(LORA_TARGETS) or adapter.get("bias") != "none"
            or adapter.get("modules_to_save") is not None):
        raise ValueError("Initialization LoRA structure differs from the approved r16 alpha32 adapter")
    per_epoch = math.ceil(n_train / args.global_batch)
    config = {k: v for k, v in vars(args).items() if k not in ("resume", "prepare_only", "prepare_reference")}
    for key in ("model", "data", "out", "init_adapter", "model_lock"):
        config[key] = str(Path(config[key]).resolve())
    config.update(stage=STAGE, n_train=n_train, n_validation=n_val, updates_per_epoch=per_epoch,
                  total_updates=per_epoch * args.epochs, world_size=4 if not args.smoke else int(os.environ.get("WORLD_SIZE", "1")),
                  data_sha256=sha256_file(data / "manifest.json"),
                  init_adapter_identity=identity, initialization_policy=approved, base_files_sha256=base_hashes,
                  model_identity=old_config["model_identity"], model_lock_sha256=sha256_file(args.model_lock),
                  source_sha256={name: sha256_file(ROOT / name) for name in SOURCES},
                  eval_every=args.eval_every or math.ceil(per_epoch / 5), save_every=args.save_every or math.ceil(per_epoch / 5),
                  objective="0.6*(-sum(p*R)) + 0.4*CE + 0.001*KL(p||fixed_initialization)",
                  reward_weight=.6, ce_weight=.4, kl_weight=.001, reward_range=[0, 1],
                  advantage_whitening=False, temperature=1.0, precision="bf16", adaptation="lora_only",
                  lora_r=16, lora_alpha=32, stored_lora_dropout=adapter.get("lora_dropout"),
                  training_dropout="disabled", weight_decay=0., betas=[.9, .95], gradient_clip=1.,
                  physical_devices=[0, 3, 6, 7],
                  reference_policy="fixed " + approved["label"] + "; exact native option probabilities; float64 cache",
                  reference_adapter=str(init), reference_adapter_identity=identity,
                  strict_history_gt50_training=True, training_data_origin="fresh additional raw targets; prior training targets excluded",
                  reference_shard_rows=256, baseline_before_updates=True,
                  mmlu_policy=train.manifest["mmlu_policy"],
                  validation_policy=train.manifest["validation_policy"], training_domain_counts=train.manifest["domain_counts"])
    return train, validation, audit, config


def reference_identity(config):
    return {key: config[key] for key in ("stage", "data_sha256", "init_adapter_identity", "base_files_sha256",
            "source_sha256", "n_train", "n_validation", "world_size", "precision", "temperature",
            "eval_micro_max_rows", "eval_micro_max_tokens", "reference_shard_rows")}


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
            raise ValueError("Native item differs from selected Stage-3 row")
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
    directory = output / "reference"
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
    if rank == 0:
        atomic_json(directory / "COMPLETE", {"identity_sha256": identity_sha, "shards": sealed})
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
    atomic_json(temporary / "COMPLETE", {"adapter_sha256": sha256_file(temporary / "adapter_model.safetensors"),
                                       "run_config_sha256": sha256_file(temporary / "run_config.json")})
    os.replace(temporary, target)
    return target


def validate_checkpoint(path, output, config):
    if path.parent != output / "checkpoints":
        raise ValueError("Resume checkpoint belongs to another run")
    seal = json.loads((path / "COMPLETE").read_text())
    for name, key in (("adapter_model.safetensors", "adapter_sha256"), ("run_config.json", "run_config_sha256")):
        if sha256_file(path / name) != seal[key]:
            raise ValueError("Stage-3 checkpoint seal mismatch")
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
    from decider_usersim.stage3_objective import stage3_loss, summarize_stage3_metrics
    if not args.smoke and (world != 4 or os.environ.get("CUDA_VISIBLE_DEVICES") != "0,3,6,7"):
        raise ValueError("Production Stage 3 requires four ranks on physical GPUs 0,3,6,7")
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
        (output / "STOPPED.json").unlink(missing_ok=True)
    random.seed(args.seed + rank); np.random.seed(args.seed + rank); torch.manual_seed(args.seed + rank)
    log("loading_model", adapter=str(resume or args.init_adapter), world_size=world)
    model, loading = load_decision_model(args.model, str(resume or args.init_adapter))
    loading.update(verify_loaded_adapter(model, resume or args.init_adapter))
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
    if resume:
        saved = torch.load(resume / "trainer_state.pt", map_location="cpu", weights_only=False)
        frozen_config(saved["config"], config)
        progress = dict(saved["progress"])
        validate_progress(progress, config["n_train"], args.global_batch, args.epochs)
        if len(saved["rng_by_rank"]) != world:
            raise ValueError("Resume world/RNG coverage mismatch")
        optimizer.load_state_dict(saved["optimizer"]); scheduler.load_state_dict(saved["scheduler"])
        if scheduler.last_epoch != progress["update"]:
            raise ValueError("Scheduler and progress mismatch")
        restore_rng(saved["rng_by_rank"][rank]); del saved
    ddp = DistributedDataParallel(model, device_ids=[local], broadcast_buffers=False) if world > 1 else model
    def checkpoint(reason):
        rng = capture_rng(); states = [None] * world if rank == 0 else None
        if world > 1:
            dist.gather_object(rng, states, dst=0)
        else:
            states = [rng]
        if rank == 0:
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
            metrics = summarize_stage3_metrics(records)
            metrics.update(update=progress["update"], baseline=baseline, split="validation", stage=STAGE,
                           data_sha256=config["data_sha256"], elapsed_s=time.monotonic() - begin,
                           mmlu_evaluated=any(row["domain"] == "mmlu" for row in validation.rows[:config["n_validation"]]), smoke=args.smoke)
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
    keys = sorted({f"{row['domain']}/{row['action']}" for row in train.rows[:config["n_train"]]})
    first_backward = True
    log("training_start", progress=progress, total_updates=config["total_updates"], effective_batch=args.global_batch)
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
                    loss, stats = stage3_loss(logits, batch["golds"], batch["nopts"], ordered, reference)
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
                    by_action=by_action)
            should_stop = stopped() or bool(args.max_updates and progress["update"] >= args.max_updates)
            should_eval = not should_stop and interval_due(progress, config["eval_every"])
            improved = evaluate() if should_eval else False
            should_stop = should_stop or stopped()
            if improved or should_stop or interval_due(progress, config["save_every"]):
                checkpoint("epoch_end" if endpoint else "stop" if should_stop else "best" if improved else "interval")
            if should_stop:
                mark("STOPPED", "stop_requested_or_smoke_limit"); return
    if progress["questions_seen"] != args.epochs * config["n_train"] or progress["update"] != config["total_updates"]:
        raise ValueError("Final exact-two-epoch accounting failed")
    checkpoint("finished"); mark("FINISHED", "exactly_two_fresh_stage3_epochs_complete")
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
            if args.out:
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
