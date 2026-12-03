#!/usr/bin/env python3
"""Native Decider LoRA CE with exact epoch coverage on DDP ranks."""

import argparse
import faulthandler
from contextlib import nullcontext
from datetime import datetime, timedelta
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "vendor" / "decider"))

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from decider.model import collate
from decider.train import loss_fn
from decider_usersim.runtime import (
    LORA_TARGETS, StopRequest, assert_zero_lora, atomic_json, audit_adapter_gradients, capture_rng, epoch_order, global_batches,
    configure_gradient_checkpointing, import_zero_shot_result, load_decision_model, original_base_for_evaluation,
    lr_factor, microbatches, prepare_resume_markers, prune_checkpoints, question_loss_weight, restore_rng,
    save_baseline_checkpoint, save_checkpoint, sha256_file, state_fingerprint, summarize_predictions,
    validate_balanced_validation, validate_item, validate_migration_checkpoint, validate_progress, validate_resume_config, validate_zero_shot_import,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--validation-data", help="Separate validation-only cache; defaults to --data")
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--global-batch", type=int, default=32)
    parser.add_argument("--micro-max-rows", type=int, default=8,
                        help="At 8K, token budget restricts batches to two; shorter MMLU may pack up to eight")
    parser.add_argument("--micro-max-tokens", type=int, default=16384)
    parser.add_argument("--eval-micro-max-rows", type=int)
    parser.add_argument("--eval-micro-max-tokens", type=int)
    parser.add_argument("--gradient-checkpointing", choices=("on", "off"), default="on")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup", type=int, default=150)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--keep-last", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--resume", help="A COMPLETE checkpoint directory, or 'latest'")
    parser.add_argument("--migrate-from", help="Migrate a training checkpoint to a fresh run with authorized validation/memory changes")
    parser.add_argument("--eval-before-training", action="store_true")
    parser.add_argument("--zero-shot-from", help="Reuse a verified complete step-0 baseline from another run; fresh production runs only")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-updates", type=int, default=0, help="Stop and checkpoint at this absolute update; smoke only")
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--validation-limit", type=int, default=0)
    args = parser.parse_args()
    args.validation_data = args.validation_data or args.data
    args.eval_micro_max_rows = args.micro_max_rows if args.eval_micro_max_rows is None else args.eval_micro_max_rows
    args.eval_micro_max_tokens = args.micro_max_tokens if args.eval_micro_max_tokens is None else args.eval_micro_max_tokens
    if args.epochs != 4:
        parser.error("This experiment is defined as exactly 4 epochs")
    if min(args.global_batch, args.micro_max_rows, args.micro_max_tokens, args.eval_micro_max_rows, args.eval_micro_max_tokens, args.keep_last, args.log_every) < 1:
        parser.error("Batch, token, retention, and log limits must be positive")
    if min(args.warmup, args.eval_every, args.save_every, args.max_updates, args.train_limit, args.validation_limit) < 0:
        parser.error("Intervals and subset limits must be nonnegative")
    if not args.smoke and (args.max_updates or args.train_limit or args.validation_limit):
        parser.error("Early-stop/subset debug flags require --smoke")
    if args.zero_shot_from and (args.resume or args.smoke or args.migrate_from):
        parser.error("--zero-shot-from is only valid for a fresh, non-smoke run")
    if args.migrate_from and (args.resume or args.smoke):
        parser.error("--migrate-from requires a fresh non-smoke output; it is distinct from --resume")
    return args


def main():
    args = parse_args()
    from decider_usersim.data import TokenizedQuestions

    rank = int(os.environ.get("RANK", "0")); world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not torch.cuda.is_available():
        raise RuntimeError("This trainer requires CUDA; CPU-only verification lives in test_decider_runtime.py")
    torch.cuda.set_device(local_rank)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Native BF16 support is required")
    device = torch.device("cuda", local_rank)
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(hours=12))
    output = Path(args.out).resolve()
    output.mkdir(parents=True, exist_ok=True)
    log_handle = (output / "training.jsonl").open("a", buffering=1) if rank == 0 else None

    def log(event, **values):
        if rank == 0:
            record = {"time": datetime.now().astimezone().isoformat(timespec="seconds"), "pid": os.getpid(), "event": event, **values}
            line = json.dumps(record, ensure_ascii=False, allow_nan=False)
            print(line, flush=True); log_handle.write(line + "\n")

    request = StopRequest(output / "control.json")
    signal.signal(signal.SIGTERM, request.signal)
    signal.signal(signal.SIGINT, request.signal)
    if args.resume:
        # All ranks check the request; rank zero alone mutates old status markers.
        if request.requested():
            raise ValueError("Resume blocked: control.json still requests stop; explicitly clear the request before resuming")
        if rank == 0:
            prepare_resume_markers(output)
        if world > 1:
            dist.barrier()

    def stop_requested():
        flag = torch.tensor(int(request.requested()), device=device)
        if world > 1:
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        return bool(flag.item())

    random.seed(args.seed + rank); np.random.seed(args.seed + rank); torch.manual_seed(args.seed + rank)
    train = TokenizedQuestions(args.data, "train")
    validation = TokenizedQuestions(args.validation_data, "validation")
    n_train = min(len(train), args.train_limit) if args.train_limit else len(train)
    n_validation = min(len(validation), args.validation_limit) if args.validation_limit else len(validation)
    if not n_train or not n_validation:
        raise ValueError("Training and validation must both be nonempty")
    if not args.smoke and n_train != 110000:
        raise ValueError(f"Expected exactly 110000 training questions; found {n_train}")
    external_validation = Path(args.validation_data).resolve() != Path(args.data).resolve()
    expected_validation = 19996 if external_validation else 20190
    if not args.smoke and n_validation != expected_validation:
        raise ValueError(f"Expected exactly {expected_validation} validation questions; found {n_validation}")
    manifest_path = Path(args.data) / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    validation_manifest_path = Path(args.validation_data) / "manifest.json"
    validation_manifest = json.loads(validation_manifest_path.read_text())
    updates_per_epoch = math.ceil(n_train / args.global_batch)
    total_updates = updates_per_epoch * args.epochs
    model_path = Path(args.model).resolve()
    model_identity = {"path": str(model_path), "config_sha256": sha256_file(model_path / "config.json")}
    for name in ("model_lock.json", "decider_config.json", "model.safetensors.index.json"):
        if (model_path / name).exists():
            model_identity[name + "_sha256"] = sha256_file(model_path / name)
    model_lock = ROOT / "configs" / "decider_model_lock.json"
    if model_lock.exists():
        model_identity["model_lock_sha256"] = sha256_file(model_lock)
    upstream_revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT / "vendor" / "decider", text=True).strip()
    config = {**vars(args), "model_identity": model_identity, "data_sha256": sha256_file(manifest_path),
              "upstream_revision": upstream_revision, "world_size": world, "n_train": n_train,
              "source_sha256": {name: sha256_file(ROOT / name) for name in
                                ("scripts/train_decider_ddp.py", "src/decider_usersim/runtime.py", "src/decider_usersim/data.py")},
              "n_validation": n_validation, "updates_per_epoch": updates_per_epoch, "total_updates": total_updates,
              "weight_decay": 0.0, "betas": [.9, .95], "precision": "bf16", "objective": "upstream_decider_CE_only",
              "all_parameters_trainable": False, "adaptation": "lora_only", "temperature": 1.0, "isolated_levels": False,
              "lora_r": 16, "lora_alpha": 32, "lora_dropout": .05, "lora_targets": list(LORA_TARGETS),
              "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"), "data_manifest": manifest,
              "validation_manifest": validation_manifest, "validation_sha256": sha256_file(validation_manifest_path),
              "validation_distribution": "balanced_8binary_2ordinal" if external_validation else "natural_heldout"}
    resume = None; migration = None
    if args.resume:
        resume = Path((output / "latest_checkpoint.txt").read_text().strip()) if args.resume == "latest" else Path(args.resume).resolve()
        if not (resume / "COMPLETE").exists():
            raise ValueError(f"Checkpoint lacks COMPLETE marker: {resume}")
        saved_config = json.loads((resume / "run_config.json").read_text())
        if saved_config.get("baseline_only"):
            raise ValueError("A baseline-only checkpoint cannot resume training")
        validate_resume_config(saved_config, config)
    elif (output / "run_config.json").exists():
        raise ValueError("Output directory already contains a run; explicitly --resume or use a fresh --out")
    if args.migrate_from:
        migration = Path(args.migrate_from).resolve()
        saved_config = json.loads((migration / "run_config.json").read_text())
        proof = [validate_migration_checkpoint(migration, config, ROOT) if rank == 0 else None]
        if world > 1:
            dist.broadcast_object_list(proof, src=0)
        migration_proof = proof[0]
    elif external_validation and not args.smoke:
        if rank == 0:
            validate_balanced_validation(config, ROOT)
        if world > 1:
            dist.barrier()
    zero_shot_package = None
    if args.zero_shot_from:
        if rank == 0:
            zero_shot_package = validate_zero_shot_import(args.zero_shot_from, config, ROOT)
        if world > 1:
            dist.barrier()
    def startup_trace(phase):
        print(json.dumps({"event": "initializing", "phase": phase, "rank": rank,
                          "pid": os.getpid(), "time": datetime.now().astimezone().isoformat()}), flush=True)

    faulthandler.enable()
    faulthandler.dump_traceback_later(90, repeat=False)
    startup_trace("loading_model_and_lora")
    source_checkpoint = resume or migration
    model, loading_info = load_decision_model(str(model_path), str(source_checkpoint) if source_checkpoint else None)
    configure_gradient_checkpointing(model, args.gradient_checkpointing)
    if args.zero_shot_from:
        assert_zero_lora(model)
    startup_trace("moving_model_to_gpu")
    model.to(device)
    startup_trace("model_on_gpu")
    parameter_count = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    config.update(total_parameters=parameter_count, trainable_parameters=trainable_count,
                  frozen_parameters=parameter_count - trainable_count)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, betas=(.9, .95), weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_factor(step, args.warmup, total_updates))
    progress = {"update": 0, "epoch": 0, "next_batch": 0, "questions_seen": 0, "tokens_seen": 0,
                "best_nll": None, "best_step": None, "last_eval_step": None, "epoch_endpoint": False}
    if source_checkpoint:
        saved = torch.load(source_checkpoint / "trainer_state.pt", map_location="cpu", weights_only=False)
        if resume:
            validate_resume_config(saved["config"], config)
        elif saved["config"] != saved_config:
            raise ValueError("Migration trainer state config differs from its checkpoint metadata")
        if len(saved["rng_by_rank"]) != world:
            raise ValueError("Missing per-rank RNG checkpoint state")
        optimizer.load_state_dict(saved["optimizer"]); scheduler.load_state_dict(saved["scheduler"])
        progress = dict(saved["progress"])
        validate_progress(progress, n_train, args.global_batch, args.epochs)
        if scheduler.last_epoch != progress["update"]:
            raise ValueError("Checkpoint scheduler and update disagree")
        rank_rng = saved["rng_by_rank"][rank]
        if migration:
            progress.update(best_nll=None, best_step=None, last_eval_step=None, migration_baseline_pending=True)
        del saved
    startup_trace("constructing_ddp")
    ddp = DistributedDataParallel(model, device_ids=[local_rank], broadcast_buffers=False) if world > 1 else model
    startup_trace("ddp_ready")
    faulthandler.cancel_dump_traceback_later()
    if source_checkpoint:
        restore_rng(rank_rng)
    if rank == 0:
        if not resume:
            atomic_json(output / "run_config.json", config)
        atomic_json(output / "loading_info.json", loading_info)
        if migration:
            atomic_json(output / "migration.json", {**migration_proof, "retained_progress": progress})
    log("resume" if resume else "start", resume=str(resume) if resume else None, progress=progress,
        train_questions=n_train, validation_questions=n_validation, total_updates=total_updates,
        parameters=parameter_count, world_size=world, physical_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        trainable_parameters=trainable_count, frozen_parameters=parameter_count-trainable_count,
        effective_question_batch=args.global_batch, max_padded_microbatch_tokens=args.micro_max_tokens)
    if migration:
        log("migration_loaded", update=progress["update"], questions_seen=progress["questions_seen"],
            source_checkpoint=str(migration), validation_sha256=config["validation_sha256"],
            allowed_configuration_changes=migration_proof["allowed_configuration_changes"],
            numerical_reproducibility=migration_proof["numerical_reproducibility"])

    def checkpoint(reason):
        local_rng = capture_rng()
        states = [None] * world if rank == 0 else None
        if world > 1:
            dist.gather_object(local_rng, states, dst=0)
        else:
            states = [local_rng]
        if rank == 0:
            path = save_checkpoint(model, optimizer, scheduler, progress, config, states, output / "checkpoints", model_path)
            temp = output / "latest_checkpoint.txt.tmp"; temp.write_text(str(path) + "\n"); os.replace(temp, output / "latest_checkpoint.txt")
            if progress["best_step"] == progress["update"]:
                (output / "best_checkpoint.txt").write_text(str(path) + "\n")
            removed = prune_checkpoints(output / "checkpoints", args.keep_last, progress["best_step"])
            log("checkpoint", update=progress["update"], path=str(path), reason=reason, removed=removed,
                free_disk_gb=__import__("shutil").disk_usage(output).free / 1e9)
        if world > 1:
            dist.barrier()
        restore_rng(local_rng)

    def mark_status(status, reason):
        if rank == 0:
            atomic_json(output / (status + ".json"), {
                "status": status.lower(), "reason": reason, "progress": progress,
                "checkpoint": (output / "latest_checkpoint.txt").read_text().strip(),
                "time": datetime.now().astimezone().isoformat(timespec="seconds"),
            })

    def evaluate():
        rng = capture_rng(); started = time.monotonic(); model.eval()
        stage = "zero_shot" if progress["update"] == 0 else "validation"
        records = []
        indices = list(range(rank, n_validation, world))
        log("evaluation_start", update=progress["update"], stage=stage, global_expected_questions=n_validation,
            rank=rank, local_expected_questions=len(indices), progress_scope="rank_0_local")
        next_progress = 200
        with torch.inference_mode():
            for group in microbatches(indices, validation.lengths, args.eval_micro_max_rows, args.eval_micro_max_tokens):
                if request.requested():
                    break
                items = [validation[i] for i in group]
                for item in items:
                    validate_item(item)
                batch = collate(items, model.tok.pad_token_id)
                batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(batch).float()
                logp = torch.log_softmax(logits, dim=-1)
                for row, item in enumerate(items):
                    metadata = item.get("metadata", {})
                    options = int(item["nopts"][0]); label = int(item["golds"][0])
                    action = str(metadata.get("question_key", item.get("task", "unknown")))
                    records.append({"index": int(group[row]), "ex_id": str(item["ex_id"]), "action": action,
                                    "domain": metadata.get("domain", "kuaisar"), "label": label,
                                    "logits": logits[row, :options].cpu().tolist(),
                                    "probabilities": logp[row, :options].exp().cpu().tolist(),
                                    "nll": float(-logp[row, label]), "metadata": metadata})
                if len(records) >= next_progress or len(records) == len(indices):
                    log("evaluation_progress", update=progress["update"], stage=stage, rank=rank,
                        local_completed_questions=len(records), local_expected_questions=len(indices),
                        global_expected_questions=n_validation, progress_scope="rank_0_local",
                        elapsed_s=time.monotonic() - started)
                    next_progress = (len(records) // 200 + 1) * 200
        if stop_requested():
            log("evaluation_interrupted", update=progress["update"], stage=stage, elapsed_s=time.monotonic() - started,
                note="Partial validation discarded; saving training at the completed update boundary")
            model.train(); restore_rng(rng)
            return False
        gathered = [None] * world if rank == 0 else None
        if world > 1:
            dist.gather_object(records, gathered, dst=0)
        else:
            gathered = [records]
        payload = [None]
        if rank == 0:
            records = sorted([r for part in gathered for r in part], key=lambda r: r["index"])
            if [r["index"] for r in records] != list(range(n_validation)):
                raise RuntimeError("Validation coverage duplicated or missing questions")
            metrics = summarize_predictions(records)
            metrics.update(update=progress["update"], split="validation", stage=stage, model="Mapika/decider-2b v8 LoRA",
                           initial_base_equivalent=progress["update"] == 0,
                           validation_manifest_sha256=config["validation_sha256"],
                           validation_distribution=config["validation_distribution"],
                           elapsed_s=time.monotonic() - started, evaluated_records=len(records), smoke=args.smoke)
            directory = output / "evaluations"; directory.mkdir(exist_ok=True)
            stem = f"validation_step{progress['update']:08d}"
            prediction_path = directory / (stem + "_predictions.jsonl")
            temporary = prediction_path.with_suffix(".jsonl.tmp")
            with temporary.open("w") as handle:
                for record in records:
                    handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            os.replace(temporary, prediction_path)
            atomic_json(directory / (stem + ".json"), metrics)
            improved = progress["best_nll"] is None or metrics["nll"] < progress["best_nll"]
            payload[0] = {"nll": metrics["nll"], "improved": improved}
            log("evaluation_complete", update=progress["update"], stage=stage, nll=metrics["nll"], classification_summary=metrics["classification_summary"],
                accuracy=metrics["classification_summary"]["accuracy"], f1=metrics["classification_summary"]["binary_positive_micro_f1_at_05"],
                path=str(directory / (stem + ".json")), elapsed_s=metrics["elapsed_s"], temperature=1.0)
            with (output / "eval_metrics.jsonl").open("a") as handle:
                handle.write(json.dumps(metrics, ensure_ascii=False, allow_nan=False) + "\n")
        if world > 1:
            dist.broadcast_object_list(payload, src=0)
        progress["last_eval_step"] = progress["update"]
        if payload[0]["improved"]:
            progress["best_nll"] = payload[0]["nll"]; progress["best_step"] = progress["update"]
        model.train(); restore_rng(rng)
        return payload[0]["improved"]

    model.train()
    if progress.get("migration_baseline_pending"):
        checkpoint("migration_before_balanced_baseline")
        trained_progress = progress
        before = state_fingerprint({"adapters": {name: p for name, p in model.named_parameters() if p.requires_grad},
                                    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                                    "progress": trained_progress, "rng": capture_rng()})
        baseline_complete = False; baseline_nll = None
        try:
            with original_base_for_evaluation(model):
                progress = {"update": 0, "epoch": 0, "next_batch": 0, "questions_seen": 0, "tokens_seen": 0,
                            "best_nll": None, "best_step": None, "last_eval_step": None, "epoch_endpoint": False}
                evaluate()
                baseline_complete = progress["last_eval_step"] == 0
                baseline_nll = progress["best_nll"]
                if baseline_complete:
                    if rank == 0:
                        path = save_baseline_checkpoint(model, config, output / "baseline_checkpoints", model_path)
                        log("balanced_baseline_checkpoint", update=0, path=str(path), baseline_only=True,
                            validation_sha256=config["validation_sha256"])
                    if world > 1:
                        dist.barrier()
        finally:
            progress = trained_progress
        after = state_fingerprint({"adapters": {name: p for name, p in model.named_parameters() if p.requires_grad},
                                   "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                                   "progress": progress, "rng": capture_rng()})
        if before != after:
            raise RuntimeError("Balanced baseline changed preserved training adapter/optimizer/progress/RNG state")
        log("migration_baseline_state_restored", update=progress["update"], questions_seen=progress["questions_seen"],
            training_state_sha256=after, identical_to_before_baseline=True, baseline_complete=baseline_complete)
        if baseline_complete:
            progress.update(migration_baseline_pending=False, best_nll=baseline_nll, best_step=0, last_eval_step=0)
            if rank == 0:
                (output / "best_checkpoint.txt").write_text(str(output / "baseline_checkpoints" / "step_00000000") + "\n")
        checkpoint("migration_after_balanced_baseline" if baseline_complete else "migration_baseline_interrupted")
        if not baseline_complete or stop_requested():
            mark_status("STOPPED", "migration_baseline_interrupted_or_stop_requested")
            log("stopped", progress=progress); return
    if args.zero_shot_from:
        baseline = [None]
        if rank == 0:
            imported = import_zero_shot_result(zero_shot_package, output)
            baseline[0] = imported["nll"]
            with (output / "eval_metrics.jsonl").open("a") as handle:
                handle.write(json.dumps(imported, ensure_ascii=False, allow_nan=False) + "\n")
            log("zero_shot_imported", update=0, stage="zero_shot", source_run=str(Path(args.zero_shot_from).resolve()),
                n_questions=imported["n_questions"], nll=imported["nll"],
                accuracy=imported["classification_summary"]["accuracy"],
                f1=imported["classification_summary"]["binary_positive_micro_f1_at_05"],
                adapter_or_optimizer_reused=False, path=str(output / "evaluations" / "validation_step00000000.json"),
                provenance=str(output / "zero_shot_import.json"))
        if world > 1:
            dist.broadcast_object_list(baseline, src=0)
        progress.update(best_nll=baseline[0], best_step=0, last_eval_step=0)
        checkpoint("imported_equivalent_zero_shot")
    pending_eval = (progress["last_eval_step"] != progress["update"] and
                    (progress["epoch_endpoint"] or bool(progress["update"] and args.eval_every and progress["update"] % args.eval_every == 0)))
    if (args.eval_before_training and progress["last_eval_step"] is None) or (resume and pending_eval):
        evaluate(); checkpoint("initial_or_pending_evaluation")
    first_backward_checked = False
    for epoch in range(progress["epoch"], args.epochs):
        start_batch = progress["next_batch"] if epoch == progress["epoch"] else 0
        order = epoch_order(n_train, args.seed, epoch)
        for batch_number, global_indices in global_batches(order, args.global_batch, start_batch):
            if stop_requested() or (args.max_updates and progress["update"] >= args.max_updates):
                checkpoint("stop_requested"); mark_status("STOPPED", "stop_requested_or_smoke_limit")
                log("stopped", progress=progress); return
            started = time.monotonic(); optimizer.zero_grad(set_to_none=True)
            local_indices = global_indices[rank::world]
            groups = list(microbatches(local_indices, train.lengths, args.micro_max_rows, args.micro_max_tokens))
            dummy = not groups
            if dummy:
                groups = [[global_indices[0]]]
            stats = torch.zeros(4, device=device, dtype=torch.float64)
            for position, group in enumerate(groups):
                items = [train[i] for i in group]
                for item in items:
                    validate_item(item)
                batch = collate(items, model.tok.pad_token_id)
                batch = {k: value.to(device) if torch.is_tensor(value) else value for k, value in batch.items()}
                sync = nullcontext() if position == len(groups) - 1 or world == 1 else ddp.no_sync()
                with sync:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = ddp(batch)
                        loss, ce = loss_fn(logits, batch["golds"], batch["nopts"], brier_w=0.0, label_smooth=0.0)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite CE; refusing a corrupt optimizer update")
                    count = 0 if dummy else len(group)
                    (loss * question_loss_weight(count, len(global_indices), world)).backward()
                if not dummy:
                    stats += torch.tensor([float(ce) * len(group), len(group), sum(len(item["ids"]) for item in items),
                                           batch["input_ids"].numel()], device=device, dtype=torch.float64)
            if world > 1:
                dist.all_reduce(stats)
            if int(stats[1]) != len(global_indices):
                raise RuntimeError("Global question accounting mismatch")
            if not first_backward_checked:
                audit = audit_adapter_gradients(model)
                log("first_backward_validation", update=progress["update"] + 1, **audit)
                first_backward_checked = True
            grad_norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0, error_if_nonfinite=True)
            used_lr = optimizer.param_groups[0]["lr"]
            optimizer.step(); scheduler.step()
            progress["update"] += 1; progress["questions_seen"] += len(global_indices); progress["tokens_seen"] += int(stats[2])
            at_epoch_end = batch_number + 1 == updates_per_epoch
            progress["epoch"] = epoch + 1 if at_epoch_end else epoch
            progress["next_batch"] = 0 if at_epoch_end else batch_number + 1
            progress["epoch_endpoint"] = at_epoch_end
            if progress["update"] % args.log_every == 0 or progress["update"] <= 2 or at_epoch_end:
                memory = torch.tensor(torch.cuda.max_memory_allocated(device), device=device, dtype=torch.float64)
                if world > 1:
                    dist.all_reduce(memory, op=dist.ReduceOp.MAX)
                log("train", update=progress["update"], total_updates=total_updates, epoch=epoch,
                    next_batch=progress["next_batch"], ce=float(stats[0] / stats[1]), grad_norm=float(grad_norm), lr=used_lr,
                    actual_questions=int(stats[1]), actual_tokens=int(stats[2]), padded_tokens=int(stats[3]),
                    questions_seen=progress["questions_seen"], elapsed_s=time.monotonic() - started,
                    peak_gpu_memory_gb=float(memory) / 1e9)
            should_stop = stop_requested() or bool(args.max_updates and progress["update"] >= args.max_updates)
            should_eval = not should_stop and (at_epoch_end or bool(args.eval_every and progress["update"] % args.eval_every == 0))
            improved = evaluate() if should_eval else False
            should_stop = should_stop or stop_requested()
            if at_epoch_end or improved or should_stop or (args.save_every and progress["update"] % args.save_every == 0):
                checkpoint("epoch_end" if at_epoch_end else "best" if improved else "stop" if should_stop else "interval")
            if should_stop:
                mark_status("STOPPED", "stop_requested_or_smoke_limit")
                log("stopped", progress=progress); return
    if progress["questions_seen"] != args.epochs * n_train or progress["update"] != total_updates:
        raise RuntimeError("Final exact-epoch accounting check failed")
    mark_status("FINISHED", "exactly_four_epochs_complete")
    log("completed", progress=progress, exactly_completed_epochs=args.epochs)


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        if isinstance(error, SystemExit) and not dist.is_initialized():
            raise
        # A failed rank must not wait in NCCL teardown while its peers await it.
        detail = traceback.format_exc()
        print(detail, file=sys.stderr, flush=True)
        try:
            failure_args = argparse.ArgumentParser(add_help=False)
            failure_args.add_argument("--out")
            parsed, _ = failure_args.parse_known_args()
            if parsed.out:
                rank = int(os.environ.get("RANK", "0"))
                atomic_json(Path(parsed.out) / f"FAILED_rank{rank}.json", {
                    "status": "failed", "rank": rank, "pid": os.getpid(),
                    "time": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "exception_type": type(error).__name__, "exception": str(error), "traceback": detail,
                })
        except BaseException:
            traceback.print_exc()
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(1)
    else:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
