#!/usr/bin/env python3
"""Original Decider v8 LoRA: soft 30% x 2 epochs, then hard 70% x 2.

The soft phase uses 0.3 GT CE + 0.7 KL(teacher || student), T=1.

Every fifth of an epoch creates an immutable checkpoint and exits for external
OOD evaluation. Only a bound completion receipt permits the next training chunk.
Use --prepare-only for the full data/teacher/model CPU preflight without CUDA.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timedelta
import json
import math
import os
from pathlib import Path
import random
import signal
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "vendor" / "decider")]

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from decider.model import collate
from decider_usersim.data import TokenizedQuestions
from decider_usersim.runtime import (
    LORA_TARGETS, StopRequest, assert_zero_lora, atomic_json, audit_adapter_gradients,
    capture_rng, configure_gradient_checkpointing, epoch_order, global_batches,
    load_decision_model, lr_factor, microbatches, question_loss_weight, restore_rng,
    sha256_file,
)
from decider_usersim.mixed_distill import (
    EPOCHS, PHASES, STAGE, advance_progress, blended_distillation_loss, checkpoint_name, fresh_progress,
    hard_option_loss, load_teacher, ood_request, read_jsonl, save_checkpoint,
    schedule, soft_option_loss, validate_checkpoint, validate_native_item,
    validate_ood_acknowledgement, validate_progress, validate_resume, validate_rows,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "data", "rows", "teacher-probabilities", "teacher-manifest", "ood-manifest", "out"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--model-lock", default=str(ROOT / "configs/decider_model_lock.json"))
    parser.add_argument("--resume", help="Same-run COMPLETE checkpoint or latest; never an initialization adapter")
    parser.add_argument("--global-batch", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=10000)
    parser.add_argument("--micro-max-rows", type=int, default=8)
    parser.add_argument("--micro-max-tokens", type=int, default=80384)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--warmup", type=int, default=150)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--distill-gt-weight", type=float, default=.3)
    parser.add_argument("--distill-teacher-weight", type=float, default=.7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--gradient-checkpointing", choices=("on", "off"), default="on")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--expected-world-size", type=int, default=4)
    args = parser.parse_args(argv)
    if min(args.global_batch, args.max_length, args.micro_max_rows, args.micro_max_tokens,
           args.log_every, args.expected_world_size) < 1 or args.warmup < 0 or args.lr <= 0:
        parser.error("Batch limits, length, world size and learning rate must be positive")
    if args.max_length != 10000 or args.temperature != 1.0:
        parser.error("This experiment uses maximum 10000 student tokens and uncalibrated T=1 probabilities")
    if args.distill_gt_weight != .3 or args.distill_teacher_weight != .7:
        parser.error("The soft phase uses exactly 0.3 GT CE + 0.7 KL(teacher || student)")
    if args.micro_max_tokens < 64 * math.ceil(args.max_length / 64):
        parser.error("Token budget cannot fit one maximum-length padded sample")
    return args


def verify_base(args):
    path = Path(args.model).resolve()
    lock = json.loads(Path(args.model_lock).read_text())
    if (lock.get("repo_id") != "Mapika/decider-2b" or lock.get("tag") != "v8"
            or lock.get("rl_stage_applied") is not False
            or Path(lock.get("model_path", "")).resolve() != path
            or (path / "adapter_config.json").exists()):
        raise ValueError("Initialization must be the pinned original, non-RL Decider 2B v8 full weights")
    names = {name for name in lock["files"] if name.endswith(".safetensors")}
    names.update(("config.json", "decider_config.json", "tokenizer.json", "tokenizer_config.json"))
    actual = {}
    for name in sorted(names):
        file = path / name
        if Path(name).name != name or file.stat().st_size != lock["files"][name]["bytes"]:
            raise ValueError(f"Base weight/tokenizer file size changed: {name}")
        actual[name] = sha256_file(file)
        if actual[name] != lock["files"][name]["sha256"]:
            raise ValueError(f"Base weight/tokenizer file hash changed: {name}")
    identity = {"path": str(path), "config_sha256": actual["config.json"],
                "decider_config.json_sha256": actual["decider_config.json"],
                "model_lock_sha256": sha256_file(args.model_lock)}
    return identity, actual


def prepare(args):
    """Read-only and CPU-only; no output directory is created by this preflight."""
    data_path = Path(args.data).resolve()
    manifest_path = data_path / "manifest.json"
    marker = json.loads((data_path / "COMPLETE").read_text())
    manifest = json.loads(manifest_path.read_text())
    if marker.get("manifest_sha256") != sha256_file(manifest_path):
        raise ValueError("Native cache completion seal changed")
    for spec in manifest["splits"]["train"]["files"].values():
        path = (data_path / spec["file"]).resolve()
        if (not path.is_relative_to(data_path) or path.stat().st_size != spec["bytes"]
                or sha256_file(path) != spec["sha256"]):
            raise ValueError(f"Native cache file changed: {path}")
    # Validate full prompt bytes while streaming; retain only compact alignment
    # metadata, avoiding a multi-gigabyte copy of every historical text per rank.
    rows = []
    def row_stream():
        for row in read_jsonl(args.rows):
            rows.append({key: value for key, value in row.items() if key != "prompt"})
            yield row
    audit = validate_rows(row_stream())
    train = TokenizedQuestions(data_path, "train")
    if len(train) != len(rows):
        raise ValueError("Native cache and teacher request rows have different cardinalities")
    for index, row in enumerate(rows):
        validate_native_item(row, train[index], max_length=args.max_length)
    teachers, teacher_manifest = load_teacher(args.teacher_probabilities, args.teacher_manifest, rows, args.rows)
    identity, base_hashes = verify_base(args)
    for name, digest in manifest.get("tokenizer_files_sha256", {}).items():
        if base_hashes.get(name) != digest:
            raise ValueError("Training cache tokenizer differs from original v8")
    plan = schedule(audit["phase_counts"], args.global_batch)
    fixed_args = {key: str(Path(getattr(args, key)).resolve()) for key in
                  ("model", "model_lock", "data", "rows", "teacher_probabilities", "teacher_manifest", "ood_manifest", "out")}
    fixed_args.update({key: getattr(args, key) for key in
                       ("global_batch", "max_length", "micro_max_rows", "micro_max_tokens", "lr", "warmup",
                        "temperature", "distill_gt_weight", "distill_teacher_weight", "seed", "log_every", "gradient_checkpointing", "expected_world_size")})
    source_files = ("scripts/train_decider_mixed_distill.py", "src/decider_usersim/mixed_distill.py",
                    "src/decider_usersim/runtime.py", "src/decider_usersim/data.py",
                    "vendor/decider/decider/model.py", "vendor/decider/decider/prompt.py")
    config = {**fixed_args, "stage": STAGE, "epochs_per_phase": EPOCHS, "phase_order": list(PHASES),
              "phase_plan": plan, "model_identity": identity, "base_files_sha256": base_hashes,
              "data_sha256": sha256_file(manifest_path), "rows_sha256": sha256_file(args.rows),
              "teacher_probabilities_sha256": sha256_file(args.teacher_probabilities),
              "teacher_manifest_sha256": sha256_file(args.teacher_manifest),
              "ood_manifest_sha256": sha256_file(args.ood_manifest), "teacher": teacher_manifest,
              "n_train": len(rows), "domain_counts": audit["domain_counts"],
              "precision": "bf16", "scaler": None, "adaptation": "lora_only",
              "lora_r": 16, "lora_alpha": 32, "lora_dropout": .05, "lora_targets": list(LORA_TARGETS),
              "trainable_parameters_policy": "LoRA A/B only; tied embeddings and LM head remain frozen",
              "weight_decay": 0.0, "betas": [.9, .95], "gradient_clip": 1.0,
              "optimizer_phase_transition": "fresh AdamW and cosine schedule; retain learned adapter weights",
              "objective": "soft: 0.3*GT_CE + 0.7*KL(teacher||student) T=1; hard: one-hot CE T=1",
              "mmlu_policy": "all official splits including test are training data; no independent MMLU evaluation",
              "checkpoint_policy": "each 0.2 phase epoch, 20 boundaries; keep all adapters and required resumable state",
              "ood_policy": "external evaluation after each checkpoint; bound receipt required before next update",
              "source_sha256": {name: sha256_file(ROOT / name) for name in source_files}}
    return train, rows, teachers, audit, config


def main(argv=None):
    args = parse_args(argv)
    train, rows, teachers, audit, config = prepare(args)
    if args.prepare_only:
        print(json.dumps({"status": "PASS", "stage": STAGE, "n_train": len(rows),
                          "phase_counts": audit["phase_counts"], "phase_plan": config["phase_plan"],
                          "config": config}, ensure_ascii=False), flush=True)
        return
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world != args.expected_world_size:
        raise ValueError("Launched DDP world size differs from the sealed experiment")
    output = Path(args.out).resolve()
    for source in (Path(args.model), Path(args.data), Path(args.rows).parent, Path(args.teacher_probabilities).parent):
        source = source.resolve()
        if output == source or source in output.parents:
            raise ValueError("Training output cannot be placed inside immutable input data/model directories")
    request = StopRequest(output / "control.json")
    signal.signal(signal.SIGTERM, request.signal)
    signal.signal(signal.SIGINT, request.signal)
    if request.requested():
        raise ValueError("Stop request remains active; training will not resume automatically")
    resume = None
    progress = fresh_progress()
    if args.resume:
        resume = Path((output / "latest_checkpoint.txt").read_text().strip()) if args.resume == "latest" else Path(args.resume).resolve()
        if resume.parent != output / "checkpoints":
            raise ValueError("Resume must use a checkpoint owned by this same experiment")
        validate_checkpoint(resume)
        validate_resume(json.loads((resume / "run_config.json").read_text()), config)
        progress = json.loads((resume / "progress.json").read_text())
        validate_progress(progress, config["phase_plan"], args.global_batch)
        if progress["pending_ood"]:
            required = ood_request(resume, progress, config["ood_manifest_sha256"])
            ack_path = output / "ood_acknowledgements" / (resume.name + ".json")
            if not ack_path.is_file():
                raise ValueError(f"Resume awaits complete OOD evaluation receipt: {ack_path}")
            validate_ood_acknowledgement(required, json.loads(ack_path.read_text()))
            progress["pending_ood"] = False
    elif (output / "run_config.json").exists():
        raise ValueError("Existing output requires explicit same-run --resume")
    # A final OOD receipt can finish the campaign without loading weights or CUDA.
    if progress["phase"] == "hard" and progress["epoch"] == EPOCHS:
        if rank == 0:
            atomic_json(output / "FINISHED.json", {"status": "finished", "reason": "soft2_hard2_epochs_and_20_ood_complete",
                        "checkpoint": str(resume), "progress": progress, "time": datetime.now().astimezone().isoformat()})
            (output / "NEEDS_OOD.json").unlink(missing_ok=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA; --prepare-only performs CPU verification")
    torch.cuda.set_device(local_rank)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Native BF16 is required; no FP16 gradient scaler is used")
    device = torch.device("cuda", local_rank)
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(hours=12))
    output.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        if not resume:
            atomic_json(output / "run_config.json", config)
        for name in ("NEEDS_OOD.json", "STOPPED.json"):
            (output / name).unlink(missing_ok=True)
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    model, loading = load_decision_model(args.model, str(resume) if resume else None)
    if not resume:
        assert_zero_lora(model)
    configure_gradient_checkpointing(model, args.gradient_checkpointing)
    model.to(device)
    ddp = DistributedDataParallel(model, device_ids=[local_rank], broadcast_buffers=False) if world > 1 else model
    plan = config["phase_plan"]

    def new_optimizer(phase):
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                     lr=args.lr, betas=(.9, .95), weight_decay=0.0)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: lr_factor(step, args.warmup, plan[phase]["total_updates"]))
        return optimizer, scheduler

    optimizer, scheduler = new_optimizer(progress["phase"])
    if resume:
        saved = torch.load(resume / "trainer_state.pt", map_location="cpu", weights_only=False)
        validate_resume(saved["config"], config)
        if (saved["progress"] != json.loads((resume / "progress.json").read_text())
                or saved.get("precision") != "bf16" or saved.get("scaler", "missing") is not None
                or len(saved["rng_by_rank"]) != world):
            raise ValueError("Checkpoint state metadata or per-rank RNG is inconsistent")
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        if scheduler.last_epoch != progress["phase_update"]:
            raise ValueError("Scheduler and phase update disagree")
        restore_rng(saved["rng_by_rank"][rank])
        del saved

    def log(event, **values):
        if rank == 0:
            record = {"time": datetime.now().astimezone().isoformat(timespec="seconds"), "event": event, **values}
            line = json.dumps(record, ensure_ascii=False, allow_nan=False)
            print(line, flush=True)
            with (output / "training.jsonl").open("a") as handle:
                handle.write(line + "\n")

    def stop_requested():
        flag = torch.tensor(int(request.requested()), device=device)
        if world > 1:
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        return bool(flag.item())

    def checkpoint_and_exit(reason):
        state = capture_rng()
        states = [None] * world if rank == 0 else None
        if world > 1:
            dist.gather_object(state, states, dst=0)
        else:
            states = [state]
        if rank == 0:
            existing = output / "checkpoints" / checkpoint_name(progress)
            # A stop can arrive after acknowledging an OOD boundary but before
            # another update (including after fresh hard-phase optimizer setup).
            # The previous immutable checkpoint resumes to exactly this position;
            # never rewrite its pending-OOD bit or optimizer at the same step.
            saved_progress = progress
            if existing.exists() and resume is not None and existing == resume and not progress["pending_ood"]:
                validate_checkpoint(existing)
                path = existing
                saved_progress = json.loads((path / "progress.json").read_text())
            else:
                path = save_checkpoint(model, optimizer, scheduler, progress, config, states, output / "checkpoints", args.model)
            temporary = output / "latest_checkpoint.txt.tmp"
            temporary.write_text(str(path) + "\n")
            os.replace(temporary, output / "latest_checkpoint.txt")
            status = {"checkpoint": str(path), "progress": saved_progress, "reason": reason,
                      "time": datetime.now().astimezone().isoformat()}
            if progress["pending_ood"]:
                request_path = output / "ood_requests" / (path.name + ".json")
                atomic_json(request_path, ood_request(path, progress, config["ood_manifest_sha256"]))
                atomic_json(output / "NEEDS_OOD.json", {**status, "status": "needs_ood", "request_path": str(request_path)})
            else:
                atomic_json(output / "STOPPED.json", {**status, "status": "stopped"})
            log("checkpoint_and_release_gpus", **status)
        if world > 1:
            dist.barrier()
        restore_rng(state)

    log("resume" if resume else "start", progress=progress, loading=loading,
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        total_parameters=sum(p.numel() for p in model.parameters()), world_size=world,
        physical_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), plan=plan)
    model.train()
    first_backward = True
    for phase in PHASES[PHASES.index(progress["phase"]):]:
        if phase != progress["phase"]:
            optimizer, scheduler = new_optimizer(phase)
            progress = {**fresh_progress(phase, global_update=progress["update"], total_questions_seen=progress["questions_seen"]),
                        "tokens_seen": progress["tokens_seen"]}
            log("phase_transition", phase=phase, optimizer_state_entries=len(optimizer.state), progress=progress)
        spec = plan[phase]
        indices = audit["phase_indices"][phase]
        for epoch in range(progress["epoch"], EPOCHS):
            cursor = progress["next_batch"] if epoch == progress["epoch"] else 0
            order = [indices[i] for i in epoch_order(len(indices), args.seed + PHASES.index(phase) * 100000, epoch)]
            for batch_number, global_indices in global_batches(order, args.global_batch, cursor):
                if stop_requested():
                    checkpoint_and_exit("stop_requested_at_completed_update")
                    return
                started = time.monotonic()
                optimizer.zero_grad(set_to_none=True)
                local = global_indices[rank::world]
                groups = list(microbatches(local, train.lengths, args.micro_max_rows, args.micro_max_tokens))
                dummy = not groups
                if dummy:
                    groups = [[global_indices[0]]]
                stats = torch.zeros(7, device=device, dtype=torch.float64)
                for position, group in enumerate(groups):
                    items = [train[i] for i in group]
                    batch = collate(items, model.tok.pad_token_id)
                    batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
                    sync = nullcontext() if position == len(groups) - 1 or world == 1 else ddp.no_sync()
                    with sync:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            logits = ddp(batch)
                        if phase == "soft":
                            probabilities = torch.zeros_like(logits, dtype=torch.float32)
                            for row_number, index in enumerate(group):
                                vector = teachers[rows[index]["sample_id"]]
                                probabilities[row_number, :len(vector)] = torch.tensor(vector, device=device)
                            loss, gt_loss, kl, teacher_ce = blended_distillation_loss(
                                logits, probabilities, batch["golds"], batch["nopts"], temperature=args.temperature,
                                gt_weight=args.distill_gt_weight, teacher_weight=args.distill_teacher_weight)
                        else:
                            loss = hard_option_loss(logits, batch["golds"], batch["nopts"])
                            gt_loss = loss
                            kl = torch.zeros((), device=device)
                            teacher_ce = torch.zeros((), device=device)
                        if not torch.isfinite(loss):
                            raise FloatingPointError("Nonfinite loss; refusing optimizer update")
                        count = 0 if dummy else len(group)
                        (loss * question_loss_weight(count, len(global_indices), world)).backward()
                    if not dummy:
                        stats += torch.tensor([float(loss.detach()) * count, float(kl.detach()) * count,
                                               float(gt_loss.detach()) * count, float(teacher_ce.detach()) * count, count,
                                               sum(len(item["ids"]) for item in items), batch["input_ids"].numel()],
                                              dtype=torch.float64, device=device)
                if world > 1:
                    dist.all_reduce(stats)
                if int(stats[4]) != len(global_indices):
                    raise RuntimeError("DDP question accounting mismatch")
                if first_backward:
                    log("first_backward_validation", **audit_adapter_gradients(model))
                    first_backward = False
                norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0, error_if_nonfinite=True)
                used_lr = optimizer.param_groups[0]["lr"]
                optimizer.step()
                scheduler.step()
                progress = advance_progress(progress, batch_number=batch_number, count=len(global_indices), tokens=int(stats[5]), plan=plan)
                validate_progress(progress, plan, args.global_batch)
                if progress["update"] % args.log_every == 0 or progress["pending_ood"]:
                    log("train", **progress, total_loss=float(stats[0] / stats[4]), distill_kl=float(stats[1] / stats[4]),
                        gt_loss=float(stats[2] / stats[4]), teacher_soft_ce=float(stats[3] / stats[4]),
                        lr=used_lr, grad_norm=float(norm), actual_tokens=int(stats[5]), padded_tokens=int(stats[6]),
                        elapsed_s=time.monotonic() - started)
                if progress["pending_ood"] or stop_requested():
                    checkpoint_and_exit("scheduled_0.2_epoch_ood" if progress["pending_ood"] else "stop_requested")
                    return
    raise RuntimeError("Final training update must yield for the twentieth OOD evaluation")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        # Never wait for surviving peers after a failed DDP rank.
        if dist.is_initialized():
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
        raise
    else:
        if dist.is_initialized():
            dist.destroy_process_group()
