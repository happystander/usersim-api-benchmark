#!/usr/bin/env python3
"""Fresh original-v8 LoRA CE on all 210k original Stage1/Stage2 questions."""
from __future__ import annotations

import argparse
from collections import defaultdict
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
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from decider.model import collate
from decider_usersim.runtime import (
    LORA_TARGETS, StopRequest, assert_zero_lora, atomic_json, audit_adapter_gradients,
    capture_rng, configure_gradient_checkpointing, epoch_order, global_batches,
    load_decision_model, microbatches, question_loss_weight, restore_rng, sha256_file,
    validate_item, validate_progress, write_training_state,
)
from decider_usersim.movielens_stage2 import fresh_optimizer, fresh_progress, verify_loaded_adapter

STAGE = "joint_sft_stage1_stage2_native210k"
SOURCES = ("scripts/train_decider_joint_sft.py", "src/decider_usersim/joint_sft_data.py",
           "src/decider_usersim/stage3_data.py", "src/decider_usersim/runtime.py",
           "src/decider_usersim/data.py", "src/decider_usersim/movielens_stage2.py",
           "vendor/decider/decider/model.py", "vendor/decider/decider/prompt.py")
CONTROL_ARGUMENTS = {"resume", "prepare_only", "stop_after_epoch"}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "data", "out"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--model-lock", default=str(ROOT / "configs/decider_model_lock.json"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--global-batch", type=int, default=48)
    parser.add_argument("--max-length", type=int, default=10000)
    parser.add_argument("--micro-max-rows", type=int, default=12)
    parser.add_argument("--micro-max-tokens", type=int, default=120576)
    parser.add_argument("--eval-micro-max-rows", type=int, default=12)
    parser.add_argument("--eval-micro-max-tokens", type=int, default=120576)
    parser.add_argument("--gradient-checkpointing", choices=("on", "off"), default="on")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--warmup", type=int, default=150)
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261007)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--resume", help="latest, auto, or a COMPLETE checkpoint belonging to this run")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--stop-after-epoch", type=int, default=0,
                        help="Operational epoch barrier, excluded from frozen training configuration; 0 disables it")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-updates", type=int, default=0)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--validation-limit", type=int, default=0)
    args = parser.parse_args(argv)
    if args.epochs != 2 or args.max_length != 10000 or args.global_batch != 48:
        parser.error("Joint SFT is two epochs, global batch48 and a10000-token maximum")
    if min(args.micro_max_rows, args.micro_max_tokens, args.eval_micro_max_rows,
           args.eval_micro_max_tokens, args.log_every) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Batch, logging and LR settings must be positive and finite")
    if min(args.warmup, args.eval_every, args.save_every, args.max_updates, args.train_limit, args.validation_limit) < 0:
        parser.error("Intervals and subset sizes must be nonnegative")
    if not 0 <= args.stop_after_epoch <= args.epochs:
        parser.error("--stop-after-epoch must be0,1,or2")
    if min(args.micro_max_tokens, args.eval_micro_max_tokens) < 10048:
        parser.error("Microbatch budgets must fit one maximum-length padded question")
    if not args.smoke and (args.max_updates or args.train_limit or args.validation_limit):
        parser.error("Subset/early-stop flags require --smoke")
    return args


def frozen_arguments(args):
    return {key: value for key, value in vars(args).items() if key not in CONTROL_ARGUMENTS}


def frozen_config(saved, current):
    if saved != current:
        keys = sorted(key for key in set(saved) | set(current) if saved.get(key) != current.get(key))
        raise ValueError("Joint SFT resume configuration/source drift: " + ", ".join(keys))


def state_fingerprint(value):
    """Hash actual tensor/RNG values independently of pickle and device placement."""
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


def interval_due(progress, interval):
    if interval < 1:
        raise ValueError("Checkpoint/evaluation intervals must be positive")
    return bool(progress["update"] > 0 and (progress["epoch_endpoint"] or
                progress["next_batch"] > 0 and progress["next_batch"] % interval == 0))


def epoch_barrier_due(progress, stop_after_epoch):
    return bool(stop_after_epoch and progress["epoch_endpoint"] and progress["epoch"] >= stop_after_epoch
                and progress["last_eval_step"] == progress["update"])


def prepare(args, full_hashes=True):
    from decider_usersim.joint_sft_data import JointSFTDataset, verify_joint_sft_dataset
    data = Path(args.data).resolve()
    audit = verify_joint_sft_dataset(data, full_hashes=full_hashes)
    train, validation = JointSFTDataset(data, "train"), JointSFTDataset(data, "validation")
    n_train = min(len(train), args.train_limit) if args.train_limit else len(train)
    n_val = min(len(validation), args.validation_limit) if args.validation_limit else len(validation)
    if not n_train or not n_val or not args.smoke and (n_train, n_val) != (210000, 4000):
        raise ValueError("Joint SFT requires original210000 train and fixed4000 validation rows")
    model_path = Path(args.model).resolve()
    lock = json.loads(Path(args.model_lock).read_text())
    if (lock.get("repo_id"), lock.get("tag"), lock.get("rl_stage_applied")) != ("Mapika/decider-2b", "v8", False):
        raise ValueError("Joint SFT must start from the original un-RL v8 model")
    if Path(lock["model_path"]).resolve() != model_path:
        raise ValueError("Base model path differs from the immutable model lock")
    names = {name for name in lock["files"] if name.endswith(".safetensors")}
    names.update(("config.json", "decider_config.json", "tokenizer.json", "tokenizer_config.json"))
    base_hashes = {}
    for name in sorted(names):
        path, expected = model_path / name, lock["files"][name]
        if path.stat().st_size != expected["bytes"] or full_hashes and sha256_file(path) != expected["sha256"]:
            raise ValueError("Original base weight/config changed: " + name)
        base_hashes[name] = expected["sha256"]
    for name, digest in train.manifest["tokenizer_files_sha256"].items():
        path = (model_path / name).resolve()
        if not path.is_relative_to(model_path) or sha256_file(path) != digest:
            raise ValueError("Original native tokenizer differs from pinned base: " + name)
    per_epoch = math.ceil(n_train / args.global_batch)
    config = frozen_arguments(args)
    for key in ("model", "data", "out", "model_lock"):
        config[key] = str(Path(config[key]).resolve())
    model_identity = {"path": str(model_path), "config_sha256": base_hashes["config.json"],
                      "decider_config.json_sha256": base_hashes["decider_config.json"],
                      "model_lock_sha256": sha256_file(args.model_lock)}
    config.update(stage=STAGE, n_train=n_train, n_validation=n_val, updates_per_epoch=per_epoch,
                  total_updates=per_epoch * args.epochs, world_size=4 if not args.smoke else int(os.environ.get("WORLD_SIZE", "1")),
                  data_sha256=sha256_file(data / "manifest.json"), base_files_sha256=base_hashes,
                  model_identity=model_identity, model_lock_sha256=sha256_file(args.model_lock),
                  source_sha256={name: sha256_file(ROOT / name) for name in SOURCES},
                  eval_every=args.eval_every or math.ceil(per_epoch / 5), save_every=args.save_every or math.ceil(per_epoch / 5),
                  objective="native_option_CE_only", label_smoothing=0., brier_weight=0.,
                  initialization="original_unrl_v8_fresh_lora", initial_adapter=None,
                  optimizer_initialization="fresh", initial_base_equivalent=True,
                  precision="bf16", adaptation="lora_only", all_parameters_trainable=False,
                  lora_r=16, lora_alpha=32, lora_dropout=.05, lora_targets=list(LORA_TARGETS),
                  training_dropout="enabled_lora_0.05", weight_decay=0., betas=[.9, .95], gradient_clip=1.,
                  temperature=1., isolated_levels=False, physical_devices=[0, 3, 6, 7],
                  baseline_before_updates=True, training_domain_counts=train.manifest["domain_counts"],
                  validation_policy=train.manifest["validation_policy"],
                  epoch_barrier_policy="Checkpoint and finish heldout validation before EPOCH_READY; resume same optimizer and RNG",
                  history_policy="Keep all original native contexts without new filtering or retokenization")
    return train, validation, audit, config


def native_ce(logits, golds, nopts):
    if logits.ndim != 2 or golds.shape != nopts.shape or len(golds) != len(logits):
        raise ValueError("Native CE shape mismatch")
    if golds.dtype not in (torch.int32, torch.int64) or nopts.dtype not in (torch.int32, torch.int64):
        raise ValueError("Native CE labels/option counts must be integers")
    if torch.any(nopts < 2) or torch.any(nopts > logits.shape[1]) or torch.any(golds < 0) or torch.any(golds >= nopts):
        raise ValueError("Native CE gold/option count outside the valid range")
    valid = torch.arange(logits.shape[1], device=logits.device)[None, :] < nopts[:, None]
    if not torch.isfinite(logits[valid]).all():
        raise ValueError("Nonfinite valid native option logit")
    masked = logits.masked_fill(~valid, -torch.inf)
    calculation = masked if masked.dtype == torch.float64 else masked.float()
    per_question = F.cross_entropy(calculation, golds.long(), reduction="none")
    return per_question.mean(), per_question.detach(), calculation.detach()


def classification_summary(groups):
    """Question-weighted CE/accuracy; F1 classes are namespaced by task."""
    total, correct, ce_sum, classes = 0, 0, 0., []
    for key, group in sorted(groups.items()):
        matrix = np.asarray(group["matrix"], dtype=np.int64)
        n = int(matrix.sum())
        if not n:
            continue
        total += n; correct += int(matrix.trace()); ce_sum += float(group["ce_sum"])
        domain, action = key.split("/", 1)
        for k in range(len(matrix)):
            tp, support, predicted = int(matrix[k, k]), int(matrix[k].sum()), int(matrix[:, k].sum())
            classes.append({"domain": domain, "action": action, "class_index": k,
                            "support": support, "predicted": predicted,
                            "precision": tp / predicted if predicted else 0., "recall": tp / support if support else 0.,
                            "f1": 2 * tp / (support + predicted) if support + predicted else 0.,
                            "accuracy_ovr": (n - support - predicted + 2 * tp) / n})
    return {"n": total, "loss": ce_sum / total if total else None,
            "ce": ce_sum / total if total else None, "nll": ce_sum / total if total else None,
            "accuracy": correct / total if total else None, "micro_f1": correct / total if total else None,
            "macro_f1": sum(c["f1"] for c in classes) / len(classes) if classes else None,
            "class_namespace": "domain/action/option_index", "per_class": classes}


def summarize_ce_predictions(records):
    from scipy.stats import rankdata
    groups, domains, seen = defaultdict(list), defaultdict(list), set()
    for row in records:
        if row["sample_id"] in seen:
            raise ValueError("Duplicate validation sample identity")
        seen.add(row["sample_id"])
        k, gold = row["n_options"], row["correct_index"]
        p = np.asarray(row["probabilities"], dtype=np.float64)
        if p.shape != (k,) or not 0 <= gold < k or np.any(p < 0) or not np.isfinite(p).all() or not np.isclose(p.sum(), 1., atol=1e-7, rtol=0):
            raise ValueError("Invalid CE evaluation probabilities/label")
        nll = row.get("nll", -math.log(float(p[gold])) if p[gold] else math.inf)
        if not math.isfinite(nll):
            raise ValueError("Validation NLL must come from finite log-softmax")
        item = {**row, "_p": p, "_pred": int(p.argmax()), "nll": float(nll)}
        groups[row["domain"] + "/" + row["action"]].append(item)
        domains[row["domain"]].append(item)
    def correlation(a, b, ranked=False):
        if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
            return None
        if ranked:
            a, b = rankdata(a), rankdata(b)
        return float(np.corrcoef(a, b)[0, 1])
    def summarize(rows):
        by_task = defaultdict(list)
        for row in rows:
            by_task[row["domain"] + "/" + row["action"]].append(row)
        entries, ordinal = {}, {}
        for key, values in by_task.items():
            k = values[0]["n_options"]
            semantic = (k, values[0]["ordered"], values[0].get("option_values"))
            if any((v["n_options"], v["ordered"], v.get("option_values")) != semantic for v in values):
                raise ValueError("Inconsistent evaluation task option semantics")
            matrix = np.zeros((k, k), dtype=np.int64)
            for row in values:
                matrix[row["correct_index"], row["_pred"]] += 1
            entries[key] = {"matrix": matrix, "ce_sum": math.fsum(row["nll"] for row in values)}
            if values[0]["ordered"]:
                options = np.asarray(values[0]["option_values"], dtype=np.float64)
                if options.shape != (k,) or not np.isfinite(options).all() or np.any(np.diff(options) <= 0):
                    raise ValueError("Invalid ordinal option values")
                truth = np.asarray([options[row["correct_index"]] for row in values])
                hard = np.asarray([options[row["_pred"]] for row in values])
                expected = np.asarray([row["_p"] @ options for row in values])
                ordinal[key] = {"n": len(values), "option_values": options.tolist(),
                    "hard_mae": float(np.abs(hard - truth).mean()), "expected_mae": float(np.abs(expected - truth).mean()),
                    "hard_pearson": correlation(truth, hard), "expected_pearson": correlation(truth, expected),
                    "hard_spearman": correlation(truth, hard, True), "expected_spearman": correlation(truth, expected, True)}
        result = classification_summary(entries)
        result["ordinal_by_task"] = ordinal
        if rows:
            result["mean_confidence"] = float(np.mean([row["_p"].max() for row in rows]))
            result["entropy"] = float(np.mean([-sum(p * math.log(p) for p in row["_p"] if p > 0) for row in rows]))
        return result
    return {"overall": summarize([row for values in groups.values() for row in values]),
            "by_domain": {key: summarize(value) for key, value in sorted(domains.items())},
            "by_action": {key: summarize(value) for key, value in sorted(groups.items())}}


def make_batch(dataset, indices, model, device, max_length):
    items = [dataset[i] for i in indices]
    for index, item in zip(indices, items):
        validate_item(item)
        row = dataset.rows[index]
        if len(item["ids"]) > max_length or item["golds"] != [row["correct_index"]] or item["nopts"] != [row["n_options"]]:
            raise ValueError("Joint SFT native input differs from sealed selection")
    batch = collate(items, model.tok.pad_token_id)
    return items, {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def validate_checkpoint(path, output, config):
    if path.parent != output / "checkpoints":
        raise ValueError("Joint SFT resume checkpoint belongs to another run")
    marker = json.loads((path / "COMPLETE").read_text())
    for name, key in (("adapter_model.safetensors", "adapter_sha256"), ("run_config.json", "run_config_sha256")):
        if sha256_file(path / name) != marker[key]:
            raise ValueError("Joint SFT checkpoint seal mismatch")
    frozen_config(json.loads((path / "run_config.json").read_text()), config)


def save_checkpoint(model, optimizer, scheduler, progress, config, rng_states, output):
    directory = output / "checkpoints"; directory.mkdir(exist_ok=True)
    target = directory / f"step_{progress['update']:08d}"
    if target.exists():
        validate_checkpoint(target, output, config)
        write_training_state(target, optimizer, scheduler, progress, config, rng_states)
        return target
    temporary = directory / (target.name + f".tmp.{os.getpid()}"); temporary.mkdir()
    model.lm.save_pretrained(temporary, safe_serialization=True, save_embedding_layers=False)
    model.tok.save_pretrained(temporary)
    decider_config = json.loads((Path(config["model"]) / "decider_config.json").read_text())
    decider_config.update(temperature=1., temperature_schema_first=1., isolated_levels=False,
        adapted=True, adaptation=STAGE, training_stage=STAGE, base_model_local=config["model"],
        base_model_identity=config["model_identity"], max_training_length=10000)
    atomic_json(temporary / "decider_config.json", decider_config)
    atomic_json(temporary / "run_config.json", config)
    write_training_state(temporary, optimizer, scheduler, progress, config, rng_states)
    atomic_json(temporary / "COMPLETE", {"adapter_sha256": sha256_file(temporary / "adapter_model.safetensors"),
                                       "run_config_sha256": sha256_file(temporary / "run_config.json")})
    os.replace(temporary, target)
    return target


def main(argv=None):
    args = parse_args(argv)
    rank, world, local = (int(os.environ.get(key, default)) for key, default in (("RANK", "0"), ("WORLD_SIZE", "1"), ("LOCAL_RANK", "0")))
    train, validation, audit, config = prepare(args, full_hashes=rank == 0)
    if args.prepare_only:
        print(json.dumps({"status": "PASS", "config": config, "data_audit": audit}, ensure_ascii=False), flush=True)
        return
    if not args.smoke and (world != 4 or os.environ.get("CUDA_VISIBLE_DEVICES") != "0,3,6,7"):
        raise ValueError("Production joint SFT requires four ranks on physical GPUs0,3,6,7")
    if not torch.cuda.is_available():
        raise RuntimeError("Joint SFT requires CUDA; use --prepare-only for CPU preflight")
    torch.cuda.set_device(local); device = torch.device("cuda", local)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 GPU required")
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(hours=12))
    output = Path(args.out).resolve()
    for key in ("model", "data"):
        protected = Path(config[key])
        if output == protected or protected in output.parents:
            raise ValueError("Run output must be outside immutable model/data directories")
    output.mkdir(parents=True, exist_ok=True)
    request = StopRequest(output / "control.json")
    signal.signal(signal.SIGTERM, request.signal); signal.signal(signal.SIGINT, request.signal)
    if request.requested():
        raise ValueError("Active stop request; explicitly clear it before resume")
    progress = fresh_progress()
    log_handle = (output / "training.jsonl").open("a", buffering=1) if rank == 0 else None
    def log(event, **values):
        if rank == 0:
            row = {"time": datetime.now().astimezone().isoformat(timespec="seconds"), "pid": os.getpid(), "event": event, **values}
            line = json.dumps(row, ensure_ascii=False, allow_nan=False)
            print(line, flush=True); log_handle.write(line + "\n")
            atomic_json(output / "status.json", {**row, "progress": progress})
    def stopped():
        value = torch.tensor(int(request.requested()), device=device)
        if world > 1:
            dist.all_reduce(value, op=dist.ReduceOp.MAX)
        return bool(value.item())
    resume = None
    if (output / "run_config.json").exists():
        if not args.resume:
            raise ValueError("Existing joint SFT run requires explicit --resume")
        frozen_config(json.loads((output / "run_config.json").read_text()), config)
        pointer = output / "latest_checkpoint.txt"
        resume = Path(pointer.read_text().strip()) if args.resume in ("latest", "auto") else Path(args.resume).resolve()
        validate_checkpoint(resume, output, config)
    elif args.resume:
        raise ValueError("Cannot resume an absent joint SFT run")
    if rank == 0:
        atomic_json(output / "run_config.json", config); atomic_json(output / "data_audit.json", audit)
        for name in SOURCES:
            target = output / "provenance" / name; target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, target)
        for name in ("STOPPED.json", "EPOCH_READY.json"):
            (output / name).unlink(missing_ok=True)
    # Fresh LoRA starts identically on every rank; DDP also broadcasts rank0.
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    log("loading_model", adapter=str(resume) if resume else None, original_base=not bool(resume), world_size=world)
    model, loading = load_decision_model(args.model, str(resume) if resume else None)
    if resume:
        loading.update(verify_loaded_adapter(model, resume))
    else:
        assert_zero_lora(model)
        loading.update(initialization="original_unrl_v8_fresh_lora", initial_adapter=None, zero_lora_b_verified=True)
    configure_gradient_checkpointing(model, args.gradient_checkpointing); model.to(device)
    optimizer, scheduler, progress = fresh_optimizer(model, args.lr, args.warmup, config["total_updates"])
    rank_rng = None
    expected_resume = None
    if resume:
        saved = torch.load(resume / "trainer_state.pt", map_location="cpu", weights_only=False)
        frozen_config(saved["config"], config); progress = dict(saved["progress"])
        validate_progress(progress, config["n_train"], args.global_batch, args.epochs)
        if len(saved["rng_by_rank"]) != world:
            raise ValueError("Missing per-rank RNG states")
        expected_resume = {key: state_fingerprint(saved[key]) for key in ("optimizer", "scheduler")}
        expected_resume["rng"] = state_fingerprint(saved["rng_by_rank"][rank])
        optimizer.load_state_dict(saved["optimizer"]); scheduler.load_state_dict(saved["scheduler"])
        if scheduler.last_epoch != progress["update"]:
            raise ValueError("Resume scheduler and progress disagree")
        rank_rng = saved["rng_by_rank"][rank]; del saved
    ddp = DistributedDataParallel(model, device_ids=[local], broadcast_buffers=False) if world > 1 else model
    if rank_rng is not None:
        restore_rng(rank_rng)
        actual_resume = {"optimizer": state_fingerprint(optimizer.state_dict()),
                         "scheduler": state_fingerprint(scheduler.state_dict()),
                         "rng": state_fingerprint(capture_rng())}
        if actual_resume != expected_resume:
            raise ValueError("Loaded optimizer/scheduler/RNG values differ from the saved checkpoint")
        proof = {"rank": rank, "local_rank": local, "state_sha256": actual_resume}
        proofs = [None] * world if rank == 0 else None
        if world > 1:
            dist.gather_object(proof, proofs, dst=0)
        else:
            proofs = [proof]
        log("resume_state_exactly_verified", checkpoint=str(resume), progress=dict(progress),
            trainer_state_sha256=sha256_file(resume / "trainer_state.pt"), ranks=proofs)
    else:
        random.seed(args.seed + rank); np.random.seed(args.seed + rank); torch.manual_seed(args.seed + rank)
    if rank == 0:
        atomic_json(output / "loading_info.json", loading)
        if not resume:
            atomic_json(output / "initialization_proof.json", {**loading, "base_files_sha256": config["base_files_sha256"],
                "model_identity": config["model_identity"], "optimizer_state_empty": not bool(optimizer.state),
                "scheduler_last_epoch": scheduler.last_epoch, "old_adapter_loaded": False, "old_optimizer_loaded": False})
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log("model_loaded", trainable_parameters=trainable, frozen_parameters=total - trainable,
        total_parameters=total, physical_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), resume=bool(resume))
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
            atomic_json(output / (status + ".json"), {"status": status.lower(), "reason": reason, "progress": progress,
                "checkpoint": pointer.read_text().strip() if pointer.exists() else None,
                "time": datetime.now().astimezone().isoformat(timespec="seconds")})
    def evaluate():
        rng = capture_rng(); started = time.monotonic(); model.eval(); records = []
        log("evaluation_start", update=progress["update"], baseline=progress["update"] == 0, n_validation=config["n_validation"])
        with torch.inference_mode():
            for group in microbatches(list(range(rank, config["n_validation"], world)), validation.lengths,
                                     args.eval_micro_max_rows, args.eval_micro_max_tokens):
                if request.requested():
                    break
                _, batch = make_batch(validation, group, model, device, args.max_length)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(batch)
                for j, index in enumerate(group):
                    row = validation.rows[index]; k = row["n_options"]
                    logp = torch.log_softmax(logits[j, :k].double(), dim=-1)
                    records.append({"index": index, **{key: row[key] for key in
                        ("sample_id", "domain", "action", "correct_index", "n_options", "ordered", "option_values")},
                        "student_input_sha256": row["student_input_sha256"], "logits": logits[j, :k].double().cpu().tolist(),
                        "probabilities": logp.exp().cpu().tolist(), "nll": float(-logp[row["correct_index"]])})
        if stopped():
            model.train(); restore_rng(rng); log("evaluation_interrupted", update=progress["update"])
            return False
        gathered = [None] * world if rank == 0 else None
        if world > 1:
            dist.gather_object(records, gathered, dst=0)
        else:
            gathered = [records]
        payload = [None]
        if rank == 0:
            records = sorted((row for part in gathered for row in part), key=lambda row: row["index"])
            if [row["index"] for row in records] != list(range(config["n_validation"])):
                raise ValueError("Validation coverage incomplete or repeated")
            metrics = summarize_ce_predictions(records)
            metrics.update(update=progress["update"], baseline=progress["update"] == 0, split="validation", stage=STAGE,
                data_sha256=config["data_sha256"], elapsed_s=time.monotonic() - started, smoke=args.smoke,
                objective=config["objective"], initial_base_equivalent=progress["update"] == 0)
            directory = output / "evaluations"; directory.mkdir(exist_ok=True)
            stem = f"validation_step{progress['update']:08d}"
            path = directory / (stem + "_predictions.jsonl"); temporary = path.with_suffix(".jsonl.tmp")
            with temporary.open("w") as handle:
                for row in records:
                    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            os.replace(temporary, path); atomic_json(directory / (stem + ".json"), metrics)
            with (output / "eval_metrics.jsonl").open("a") as handle:
                handle.write(json.dumps(metrics, ensure_ascii=False, allow_nan=False) + "\n")
            nll = metrics["overall"]["nll"]
            payload[0] = {"nll": nll, "improved": progress["best_nll"] is None or nll < progress["best_nll"]}
            log("evaluation_complete", update=progress["update"], overall=metrics["overall"], by_domain=metrics["by_domain"],
                path=str(directory / (stem + ".json")))
        if world > 1:
            dist.broadcast_object_list(payload, src=0)
        progress["last_eval_step"] = progress["update"]
        if payload[0]["improved"]:
            progress["best_nll"] = payload[0]["nll"]; progress["best_step"] = progress["update"]
        model.train(); restore_rng(rng)
        return payload[0]["improved"]
    def completed_or_barrier():
        if progress["epoch"] == args.epochs:
            if progress["questions_seen"] != args.epochs * config["n_train"] or progress["update"] != config["total_updates"]:
                raise ValueError("Joint SFT final exact-two-epoch accounting failed")
            if progress["last_eval_step"] != progress["update"]:
                raise ValueError("Joint SFT final validation is not complete")
            checkpoint("finished"); mark("FINISHED", "exactly_two_joint_sft_epochs_complete")
            mark("EPOCH_READY", "final_epoch_complete_for_external_evaluation")
            log("completed", progress=progress); return True
        if epoch_barrier_due(progress, args.stop_after_epoch):
            checkpoint("epoch_barrier"); mark("EPOCH_READY", "epoch_complete_for_external_evaluation")
            mark("STOPPED", "requested_epoch_boundary"); log("epoch_ready", progress=progress); return True
        return False
    model.train()
    if not resume:
        checkpoint("fresh_original_base_zero_lora")
    if progress["last_eval_step"] is None or progress["last_eval_step"] != progress["update"] and interval_due(progress, config["eval_every"]):
        evaluate(); checkpoint("baseline_or_pending_evaluation")
    if stopped():
        checkpoint("stopped_before_training"); mark("STOPPED", "stop_requested_before_training"); return
    if completed_or_barrier():
        return
    tasks = sorted({row["domain"] + "/" + row["action"] for row in train.rows[:config["n_train"]]})
    task_indices = {task: i for i, task in enumerate(tasks)}
    option_counts = {row["domain"] + "/" + row["action"]: row["n_options"] for row in train.rows[:config["n_train"]]}
    first_backward = True
    log("training_start", progress=progress, total_updates=config["total_updates"], effective_batch=args.global_batch)
    for epoch in range(progress["epoch"], args.epochs):
        start_batch = progress["next_batch"] if epoch == progress["epoch"] else 0
        for number, global_indices in global_batches(epoch_order(config["n_train"], args.seed, epoch), args.global_batch, start_batch):
            if stopped() or args.max_updates and progress["update"] >= args.max_updates:
                checkpoint("stop_requested"); mark("STOPPED", "stop_requested_or_smoke_limit"); return
            started = time.monotonic(); optimizer.zero_grad(set_to_none=True)
            groups = list(microbatches(global_indices[rank::world], train.lengths, args.micro_max_rows, args.micro_max_tokens))
            dummy = not groups
            if dummy:
                groups = [[global_indices[0]]]
            sums = torch.zeros(4, dtype=torch.float64, device=device)
            task_ce = torch.zeros(len(tasks), dtype=torch.float64, device=device)
            matrices = torch.zeros((len(tasks), 10, 10), dtype=torch.int64, device=device)
            for micro_index, group in enumerate(groups):
                items, batch = make_batch(train, group, model, device, args.max_length)
                sync = nullcontext() if micro_index == len(groups) - 1 or world == 1 else ddp.no_sync()
                with sync:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = ddp(batch)
                    loss, individual, masked = native_ce(logits, batch["golds"], batch["nopts"])
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite native CE; refusing optimizer update")
                    (loss * question_loss_weight(0 if dummy else len(group), len(global_indices), world)).backward()
                if not dummy:
                    predicted = masked.argmax(dim=-1)
                    sums += torch.tensor([float(individual.sum()), len(group), sum(len(item["ids"]) for item in items),
                                           batch["input_ids"].numel()], device=device, dtype=torch.float64)
                    for j, i in enumerate(group):
                        row = train.rows[i]; task = task_indices[row["domain"] + "/" + row["action"]]
                        task_ce[task] += individual[j].double()
                        matrices[task, row["correct_index"], predicted[j]] += 1
            if world > 1:
                dist.all_reduce(sums); dist.all_reduce(task_ce); dist.all_reduce(matrices)
            if int(sums[1]) != len(global_indices) or int(matrices.sum()) != len(global_indices):
                raise ValueError("Joint SFT distributed exact-question accounting mismatch")
            if first_backward:
                log("first_backward_validation", update=progress["update"] + 1, **audit_adapter_gradients(model))
                first_backward = False
            norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1., error_if_nonfinite=True)
            lr = optimizer.param_groups[0]["lr"]; optimizer.step(); scheduler.step()
            progress["update"] += 1; progress["questions_seen"] += len(global_indices); progress["tokens_seen"] += int(sums[2])
            endpoint = number + 1 == config["updates_per_epoch"]
            progress.update(epoch=epoch + 1 if endpoint else epoch, next_batch=0 if endpoint else number + 1, epoch_endpoint=endpoint)
            if progress["update"] <= 2 or progress["update"] % args.log_every == 0 or endpoint:
                memory = torch.tensor([torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device)], device=device, dtype=torch.float64)
                if world > 1:
                    dist.all_reduce(memory, op=dist.ReduceOp.MAX)
                cm, ce_values = matrices.cpu().numpy(), task_ce.cpu().tolist()
                entries = {task: {"matrix": cm[i, :option_counts[task], :option_counts[task]], "ce_sum": ce_values[i]}
                           for i, task in enumerate(tasks) if cm[i].sum()}
                overall = classification_summary(entries)
                by_domain = {domain: classification_summary({key: value for key, value in entries.items() if key.split("/", 1)[0] == domain})
                             for domain in sorted({key.split("/", 1)[0] for key in entries})}
                log("train", update=progress["update"], total_updates=config["total_updates"], epoch=epoch,
                    fraction_epochs=progress["questions_seen"] / config["n_train"], statistics_scope="single_update",
                    loss=float(sums[0] / sums[1]), ce=float(sums[0] / sums[1]), accuracy=overall["accuracy"], macro_f1=overall["macro_f1"],
                    grad_norm=float(norm), lr=lr, questions=int(sums[1]), actual_tokens=int(sums[2]), padded_tokens=int(sums[3]),
                    elapsed_s=time.monotonic() - started, peak_gpu_memory_gb=float(memory[0]) / 1e9,
                    peak_gpu_reserved_gb=float(memory[1]) / 1e9, by_domain=by_domain,
                    by_action={key: classification_summary({key: value}) for key, value in entries.items()})
            should_stop = stopped() or bool(args.max_updates and progress["update"] >= args.max_updates)
            improved = evaluate() if not should_stop and interval_due(progress, config["eval_every"]) else False
            should_stop = should_stop or stopped()
            if endpoint or improved or should_stop or interval_due(progress, config["save_every"]):
                checkpoint("epoch_end" if endpoint else "stop" if should_stop else "best" if improved else "interval")
            if should_stop:
                mark("STOPPED", "stop_requested_or_smoke_limit"); return
            if completed_or_barrier():
                return
    raise RuntimeError("Joint SFT loop ended without a completed-epoch marker")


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
