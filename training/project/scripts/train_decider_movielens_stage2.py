#!/usr/bin/env python3
"""MovieLens stage two: weights-only initialization, fresh two-epoch LoRA CE."""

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
    LORA_TARGETS, StopRequest, atomic_json, audit_adapter_gradients, capture_rng, epoch_order, global_batches,
    configure_gradient_checkpointing, load_decision_model, lr_factor, microbatches, prepare_resume_markers,
    question_loss_weight, restore_rng, sha256_file, state_fingerprint, validate_item, validate_progress,
)
from decider_usersim.movielens_stage2 import (
    RATING_VALUES, STAGE, fresh_progress, fresh_optimizer, initial_adapter_identity, save_stage2_checkpoint,
    prune_stage2_checkpoints,
    summarize_rating_predictions, validate_stage2_resume, verify_cache, verify_loaded_adapter, verify_base_files,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--init-adapter", required=True, help="COMPLETE KuaiSAR step 6876; weights only, never optimizer/RNG")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--global-batch", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=10000)
    parser.add_argument("--micro-max-rows", type=int, default=8)
    parser.add_argument("--micro-max-tokens", type=int, default=80384)
    parser.add_argument("--eval-micro-max-rows", type=int, default=16)
    parser.add_argument("--eval-micro-max-tokens", type=int, default=160768)
    parser.add_argument("--gradient-checkpointing", choices=("on", "off"), default="on")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--warmup", type=int, default=150)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--keep-last", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--resume", help="Resume this stage's COMPLETE checkpoint or latest; preserves its optimizer and RNG")
    parser.add_argument("--eval-before-training", action="store_true", default=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-updates", type=int, default=0)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--validation-limit", type=int, default=0)
    args = parser.parse_args()
    if args.epochs != 2 or args.global_batch != 32 or args.max_length != 10000:
        parser.error("Stage two is exactly two epochs, global batch 32 and maximum actual sequence length 10000")
    if min(args.micro_max_rows, args.micro_max_tokens, args.eval_micro_max_rows, args.eval_micro_max_tokens,
           args.keep_last, args.log_every) < 1 or args.lr <= 0:
        parser.error("Batch/token limits, learning rate, retention and logging limits must be positive")
    if min(args.warmup, args.eval_every, args.save_every, args.max_updates, args.train_limit, args.validation_limit) < 0:
        parser.error("Intervals and subset limits must be nonnegative")
    if not args.smoke and (args.max_updates or args.train_limit or args.validation_limit):
        parser.error("Subset or early-stop flags require --smoke")
    if min(args.micro_max_tokens, args.eval_micro_max_tokens) < 10048:
        parser.error("Microbatch token budgets must fit 10000 actual tokens padded to 10048")
    return args

def main():
    args = parse_args()
    from decider_usersim.data import TokenizedQuestions

    rank = int(os.environ.get("RANK", "0")); world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not args.smoke and (world != 4 or os.environ.get("CUDA_VISIBLE_DEVICES") != "0,5,6,7"):
        raise RuntimeError("Production MovieLens training requires physical GPUs 0,5,6,7 and four ranks")
    if not torch.cuda.is_available():
        raise RuntimeError("This trainer requires CUDA; CPU-only verification lives in test_decider_runtime.py")
    torch.cuda.set_device(local_rank)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Native BF16 support is required")
    device = torch.device("cuda", local_rank)
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(hours=12))
    output = Path(args.out).resolve()
    for protected in (Path(args.model).resolve(), Path(args.data).resolve(), Path(args.init_adapter).resolve()):
        if output == protected or protected in output.parents:
            raise ValueError("New training output must be outside the model, input cache and initialization archive")
    if (output / "run_config.json").exists():
        existing = json.loads((output / "run_config.json").read_text())
        if existing.get("stage") != STAGE:
            raise ValueError("Refusing to mutate or resume a run from another training stage")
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
    validation = TokenizedQuestions(args.data, "validation")
    n_train = min(len(train), args.train_limit) if args.train_limit else len(train)
    n_validation = min(len(validation), args.validation_limit) if args.validation_limit else len(validation)
    if not n_train or not n_validation:
        raise ValueError("Training and validation must both be nonempty")
    if not args.smoke and (n_train != 100000 or n_validation != 10000):
        raise ValueError(f"Expected 100000 train and 10000 validation questions; got {n_train}/{n_validation}")
    manifest_path = Path(args.data) / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if rank == 0:
        cache_proof = verify_cache(args.data, manifest)
    if world > 1:
        dist.barrier()
    # The test split is inspected only for cache integrity by verify_cache. It is
    # never instantiated as a model dataset or used for selection in this process.
    validation_manifest_path = manifest_path
    validation_manifest = manifest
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
    base_proof = [verify_base_files(model_path, model_identity, manifest, ROOT) if rank == 0 else None]
    if world > 1:
        dist.broadcast_object_list(base_proof, src=0)
    upstream_revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT / "vendor" / "decider", text=True).strip()
    config = {**vars(args), "model_identity": model_identity, "data_sha256": sha256_file(manifest_path),
              "upstream_revision": upstream_revision, "world_size": world, "n_train": n_train,
              "source_sha256": {name: sha256_file(ROOT / name) for name in
                                ("scripts/train_decider_movielens_stage2.py", "src/decider_usersim/movielens_stage2.py",
                                 "src/decider_usersim/runtime.py", "src/decider_usersim/data.py",
                                 "vendor/decider/decider/model.py", "vendor/decider/decider/prompt.py", "vendor/decider/decider/train.py")},
              "n_validation": n_validation, "updates_per_epoch": updates_per_epoch, "total_updates": total_updates,
              "weight_decay": 0.0, "betas": [.9, .95], "precision": "bf16", "objective": "upstream_decider_CE_only",
              "all_parameters_trainable": False, "adaptation": "lora_only", "temperature": 1.0, "isolated_levels": False,
              "lora_r": 16, "lora_alpha": 32, "lora_dropout": .05, "lora_targets": list(LORA_TARGETS),
              "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"), "data_manifest": manifest,
              "validation_manifest": validation_manifest, "validation_sha256": sha256_file(validation_manifest_path),
              "validation_distribution": "balanced_ten_rating_classes", "stage": STAGE,
              "rating_values": RATING_VALUES, "init_adapter_identity": initial_adapter_identity(args.init_adapter, model_identity),
              "base_files_sha256": base_proof[0],
              "test_policy": "held_out_until_training_completes; evaluate_final_and_validation_best_only"}
    resume = None
    if args.resume:
        resume = Path((output / "latest_checkpoint.txt").read_text().strip()) if args.resume == "latest" else Path(args.resume).resolve()
        if not (resume / "COMPLETE").exists():
            raise ValueError(f"Checkpoint lacks COMPLETE marker: {resume}")
        saved_config = json.loads((resume / "run_config.json").read_text())
        if saved_config.get("baseline_only"):
            raise ValueError("A baseline-only checkpoint cannot resume training")
        validate_stage2_resume(saved_config, config)
        if resume.parent.parent != output:
            raise ValueError("Stage-two resume must use a checkpoint owned by this output run")
    elif (output / "run_config.json").exists():
        raise ValueError("Output directory already contains a run; explicitly --resume or use a fresh --out")
    def startup_trace(phase):
        print(json.dumps({"event": "initializing", "phase": phase, "rank": rank,
                          "pid": os.getpid(), "time": datetime.now().astimezone().isoformat()}), flush=True)

    faulthandler.enable()
    faulthandler.dump_traceback_later(90, repeat=False)
    startup_trace("loading_model_and_lora")
    source_checkpoint = resume or Path(args.init_adapter).resolve()
    model, loading_info = load_decision_model(str(model_path), str(source_checkpoint) if source_checkpoint else None)
    configure_gradient_checkpointing(model, args.gradient_checkpointing)
    loading_info.update(verify_loaded_adapter(model, source_checkpoint))
    startup_trace("moving_model_to_gpu")
    model.to(device)
    startup_trace("model_on_gpu")
    parameter_count = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    config.update(total_parameters=parameter_count, trainable_parameters=trainable_count,
                  frozen_parameters=parameter_count - trainable_count)
    optimizer, scheduler, progress = fresh_optimizer(model, args.lr, args.warmup, total_updates)
    if resume:
        # Only same-stage resumption reads trainer_state. Initial transfer above
        # deliberately loads adapter weights and cannot inherit KuaiSAR moments.
        saved = torch.load(resume / "trainer_state.pt", map_location="cpu", weights_only=False)
        validate_stage2_resume(saved["config"], config)
        if len(saved["rng_by_rank"]) != world:
            raise ValueError("Missing per-rank RNG checkpoint state")
        optimizer.load_state_dict(saved["optimizer"]); scheduler.load_state_dict(saved["scheduler"])
        progress = dict(saved["progress"])
        validate_progress(progress, n_train, args.global_batch, args.epochs)
        if scheduler.last_epoch != progress["update"]:
            raise ValueError("Checkpoint scheduler and update disagree")
        rank_rng = saved["rng_by_rank"][rank]
        del saved
    elif optimizer.state or scheduler.last_epoch != 0 or progress != fresh_progress():
        raise RuntimeError("New-stage optimizer, scheduler and progress must start fresh")
    startup_trace("constructing_ddp")
    ddp = DistributedDataParallel(model, device_ids=[local_rank], broadcast_buffers=False) if world > 1 else model
    startup_trace("ddp_ready")
    faulthandler.cancel_dump_traceback_later()
    if resume:
        restore_rng(rank_rng)
    if rank == 0:
        if not resume:
            atomic_json(output / "run_config.json", config)
        atomic_json(output / "loading_info.json", loading_info)
        if not resume:
            atomic_json(output / "initialization.json", {
                **config["init_adapter_identity"], "new_stage": STAGE, "progress": progress,
                "optimizer_state_entries": len(optimizer.state), "scheduler_last_epoch": scheduler.last_epoch,
                "new_seed": args.seed, "rank_seed_rule": "seed + rank", "rng_reinitialized": True,
                "baseline_kind": "stage2_baseline: transferred trained LoRA, not a zero-shot base",
            })
            atomic_json(output / "cache_integrity.json", {"files_sha256": cache_proof, "status": "PASS"})
            for relative in config["source_sha256"]:
                target = output / "provenance" / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                __import__("shutil").copy2(ROOT / relative, target)
    log("resume" if resume else "start", resume=str(resume) if resume else None, progress=progress,
        train_questions=n_train, validation_questions=n_validation, total_updates=total_updates,
        parameters=parameter_count, world_size=world, physical_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        trainable_parameters=trainable_count, frozen_parameters=parameter_count-trainable_count,
        effective_question_batch=args.global_batch, max_padded_microbatch_tokens=args.micro_max_tokens)
    def checkpoint(reason):
        local_rng = capture_rng()
        states = [None] * world if rank == 0 else None
        if world > 1:
            dist.gather_object(local_rng, states, dst=0)
        else:
            states = [local_rng]
        if rank == 0:
            path = save_stage2_checkpoint(model, optimizer, scheduler, progress, config, states, output / "checkpoints", model_path)
            temp = output / "latest_checkpoint.txt.tmp"; temp.write_text(str(path) + "\n"); os.replace(temp, output / "latest_checkpoint.txt")
            if progress["best_step"] == progress["update"]:
                (output / "best_checkpoint.txt").write_text(str(path) + "\n")
            removed = prune_stage2_checkpoints(output / "checkpoints", args.keep_last, progress["best_step"])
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
        stage = "stage2_baseline" if progress["update"] == 0 else "validation"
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
                    if item["nopts"] != [10] or len(item["ids"]) > args.max_length:
                        raise ValueError("MovieLens item violates ten-option or actual token-length contract")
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
                                    "domain": metadata.get("domain", "movielens"), "label": label,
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
            metrics = summarize_rating_predictions(records)
            metrics.update(update=progress["update"], split="validation", stage=stage, model="Mapika/decider-2b v8 LoRA",
                           initial_base_equivalent=False, initial_adapter_baseline=progress["update"] == 0,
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
                accuracy=metrics["classification_summary"]["accuracy"], f1=metrics["macro_f1"], pearson_argmax=metrics["pearson_argmax"], pearson_expected=metrics["pearson_expected"],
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
    if not resume:
        checkpoint("stage2_weights_initialized_fresh_optimizer")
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
                    if item["nopts"] != [10] or len(item["ids"]) > args.max_length:
                        raise ValueError("MovieLens item violates ten-option or actual token-length contract")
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
    mark_status("FINISHED", "exactly_two_stage2_epochs_complete")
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
