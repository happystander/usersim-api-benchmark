#!/usr/bin/env python3
"""Isolated two-GPU Decider LoRA memory/throughput benchmark; plans by default.

Examples (no GPU access without --execute):
  CUDA_VISIBLE_DEVICES='' .venv-decider/bin/python scripts/benchmark_decider_memory.py --plan-only
  CUDA_VISIBLE_DEVICES=0,7 .venv-decider/bin/python scripts/benchmark_decider_memory.py --execute
  CUDA_VISIBLE_DEVICES=0,7 .venv-decider/bin/python scripts/benchmark_decider_memory.py \
      --execute --mode eval --configs 8:off,16:off,32:off

Each configuration starts a fresh torchrun and fresh base + zero-delta LoRA.
Only scratch JSON/log files are written. No adapters, optimizer checkpoints,
datasets, source weights, or production run files are saved or modified.
"""

import argparse
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
GIB = 1024 ** 3


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp." + str(os.getpid()))
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def emit(event, **values):
    print(json.dumps({"time": datetime.now(timezone.utc).isoformat(), "event": event, **values},
                     ensure_ascii=False, allow_nan=False), flush=True)


def parse_configs(value, mode):
    result = []
    for part in value.split(","):
        fields = part.strip().split(":")
        if len(fields) != 2 or fields[1] not in {"on", "off"}:
            raise ValueError("Each config must be ROWS:on or ROWS:off")
        rows = int(fields[0])
        if rows < 1 or (mode == "train" and rows > 16):
            raise ValueError("Train microbatch rows must be 1..16 (16 questions per rank)")
        config = {"rows": rows, "gradient_checkpointing": fields[1] == "on"}
        if config in result:
            raise ValueError("Duplicate benchmark config")
        result.append(config)
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=ROOT / "data/models/decider_2b_v8")
    parser.add_argument("--data", type=Path,
                        default=ROOT / "data/processed/decider_kuaisar_balanced100k_mmlu10k_8k_v2_uniform")
    parser.add_argument("--out", type=Path, help="New scratch directory; existing directories are rejected")
    run = parser.add_mutually_exclusive_group()
    run.add_argument("--execute", action="store_true", help="Authorize GPU benchmark execution on physical 0,7")
    run.add_argument("--plan-only", action="store_true", help="Print the CPU-only plan (also the default)")
    parser.add_argument("--mode", choices=("train", "eval"), default="train")
    parser.add_argument("--selection", choices=("all-8k", "padding-and-resume"), default="all-8k",
                        help="padding-and-resume: warmup + one mixed-length stress update + actual epoch-0 resume batches")
    parser.add_argument("--resume-step", type=int, default=17, help="Completed epoch-0 updates before real benchmark batches")
    parser.add_argument("--configs", help="Explicit ROWS:on/off list; disables adaptive additions")
    parser.add_argument("--max-configs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--steps", type=int, default=2, help="Measured steps after warmup, at least 2")
    parser.add_argument("--timeout", type=int, default=600, help="Hard wall timeout per fresh torchrun")
    parser.add_argument("--nccl-timeout", type=int, default=90)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-peak-fraction", type=float, default=.93)
    parser.add_argument("--min-free-gib", type=float, default=3.)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--rows", type=int, default=4, help=argparse.SUPPRESS)
    parser.add_argument("--gc", choices=("on", "off"), default="on", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.max_configs <= 5:
        parser.error("Use 1..5 configurations per invocation")
    if args.warmup < 1 or args.steps < 2:
        parser.error("Require >=1 warmup and >=2 measured steps")
    if args.timeout < 60 or not 10 <= args.nccl_timeout < args.timeout:
        parser.error("Require 10 <= NCCL timeout < config timeout, with config timeout >=60")
    if (not 0 < args.max_peak_fraction < 1 or not math.isfinite(args.min_free_gib)
            or args.min_free_gib < 0 or not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("Invalid memory margin or learning rate")
    try:
        args.initial_configs = parse_configs(args.configs or
            ("4:on,8:on,12:on" if args.mode == "train" else "8:off,16:off,32:off"), args.mode)
    except ValueError as exc:
        parser.error(str(exc))
    if args.configs and len(args.initial_configs) > args.max_configs:
        parser.error("Explicit config list exceeds --max-configs")
    if args.worker and (not args.execute or args.out is None or args.rows < 1):
        parser.error("Worker requires --execute, --out and positive --rows")
    if args.worker and args.mode == "train" and args.rows > 16:
        parser.error("A global-32 two-rank training update has only 16 rows per rank")
    if args.selection == "padding-and-resume" and (args.mode != "train" or args.steps < 4 or args.resume_step < 0):
        parser.error("padding-and-resume requires training, >=4 measured steps, and nonnegative resume step")
    return args


def plan(args):
    return {"mode": args.mode, "physical_gpus": [0, 7], "world_size": 2,
            "model": str(args.model.resolve()), "data": str(args.data.resolve()),
            "base_dtype": "bfloat16", "lora": {"r": 16, "alpha": 32, "dropout": .05},
            "global_train_batch": 32, "max_sequence_length": 8192,
            "initial_configs": args.initial_configs[:args.max_configs],
            "adaptive": not args.configs and args.mode == "train", "max_configs": args.max_configs,
            "warmup_steps": args.warmup, "measured_steps": args.steps,
            "config_timeout_seconds": args.timeout, "nccl_timeout_seconds": args.nccl_timeout,
            "memory_margins": {"max_reserved_fraction": args.max_peak_fraction, "min_device_free_gib": args.min_free_gib},
            "optimizer": {"type": "AdamW", "lr": args.lr, "betas": [.9, .95], "weight_decay": 0., "grad_clip": 1.},
            "selection": args.selection, "resume_step": args.resume_step,
            "selection_policy": ("actual unchanged cache rows; pressure microbatches deliberately place a <8192 row beside 8192 rows; "
                                 "then exact epoch0 seed42 global/rank batches, with normal production length sorting"),
            "loss": "restricted-letter mean CE * local_micro_questions * 2 / actual_global_questions",
            "adaptive_policy": "After on4/on8/on12, test off4; OOM off4 -> off2; otherwise compare off8/on16 if safe",
            "eval_policy": "eval-only process, no optimizer; independent per-rank row budget",
            "writes": "fresh scratch logs/metrics only; never save weights or optimizer state"}


def process_start_ticks(pid):
    """Linux process identity: distinguish a worker from any later PID reuse."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def kill_process_group(process, directory):
    """Elastic workers have separate sessions; explicitly terminate our own groups."""
    def groups():
        found = set()
        if process.poll() is None:
            found.add(process.pid)
        for path in directory.glob("worker_identity_rank*.json"):
            identity = json.loads(path.read_text())
            pid = identity["pid"]
            if process_start_ticks(pid) != identity["start_ticks"]:
                continue
            try:
                if os.getpgid(pid) == identity["pgid"] != os.getpgrp():
                    found.add(identity["pgid"])
            except ProcessLookupError:
                pass
        return found
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pgid in groups():
            try:
                os.killpg(pgid, sig)
            except ProcessLookupError:
                pass
        if sig == signal.SIGTERM:
            until = time.monotonic() + 8
            while groups() and time.monotonic() < until:
                time.sleep(.2)
    process.wait(timeout=8)


def safe_result(result, args):
    return (result.get("status") == "PASS"
            and result["max_reserved_fraction"] <= args.max_peak_fraction
            and result["min_device_free_bytes"] >= args.min_free_gib * GIB)


def adaptive_next(results, attempted, args):
    """At most two additions after the three on configurations; no filler allocations."""
    if args.configs or args.mode != "train":
        return None
    keyed = {(r["rows"], r["gradient_checkpointing"]): r for r in results}
    if (4, False) not in attempted:
        return {"rows": 4, "gradient_checkpointing": False}
    off4 = keyed.get((4, False), {})
    if off4.get("status") != "PASS" and (2, False) not in attempted:
        return {"rows": 2, "gradient_checkpointing": False}
    # Estimate extra activation memory above the resident model before doubling.
    def predicted_safe(previous, multiplier):
        if not safe_result(previous, args):
            return False
        for rank in previous["ranks"]:
            resident = rank["resident_allocated_before_steps"]
            projected = resident + multiplier * (rank["max_memory_allocated"] - resident)
            if projected > min(args.max_peak_fraction * rank["device_total_bytes"],
                               rank["device_total_bytes"] - args.min_free_gib * GIB):
                return False
        return True
    if (8, False) not in attempted and predicted_safe(off4, 2):
        return {"rows": 8, "gradient_checkpointing": False}
    on12 = keyed.get((12, True), {})
    if (16, True) not in attempted and predicted_safe(on12, 16 / 12):
        return {"rows": 16, "gradient_checkpointing": True}
    return None


def run_suite(args):
    description = plan(args)
    if not args.execute:
        print(json.dumps(description, ensure_ascii=False, indent=2))
        return 0
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0,7":
        raise ValueError("Execution requires explicit CUDA_VISIBLE_DEVICES=0,7")
    for path in [args.model / "model.safetensors", args.data / "COMPLETE", args.data / "manifest.json"]:
        if not path.is_file():
            raise FileNotFoundError(path)
    output = (args.out or ROOT / "results" / ("decider_memory_benchmark_" +
              datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))).resolve()
    if output.exists():
        raise FileExistsError("Use a new scratch output directory: " + str(output))
    output.mkdir(parents=True)
    description.update(source_manifest_sha256=sha256_file(args.data / "manifest.json"),
                       benchmark_script_sha256=sha256_file(__file__),
                       runtime_sha256=sha256_file(ROOT / "src/decider_usersim/runtime.py"),
                       python=sys.executable, output=str(output))
    atomic_json(output / "plan.json", description)
    results = []
    attempted = set()
    queue = list(args.initial_configs[:args.max_configs])
    while len(results) < args.max_configs:
        config = queue.pop(0) if queue else adaptive_next(results, attempted, args)
        if config is None:
            break
        rows, gc = config["rows"], config["gradient_checkpointing"]
        attempted.add((rows, gc))
        name = f"{len(results)+1:02d}_{args.mode}_rows{rows}_gc{'on' if gc else 'off'}"
        directory = output / name
        directory.mkdir()
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1", "--nproc-per-node=2",
                   "--max-restarts=0", str(Path(__file__).resolve()), "--worker", "--execute", "--mode", args.mode,
                   "--model", str(args.model.resolve()), "--data", str(args.data.resolve()), "--out", str(directory),
                   "--rows", str(rows), "--gc", "on" if gc else "off", "--warmup", str(args.warmup),
                   "--steps", str(args.steps), "--seed", str(args.seed), "--lr", str(args.lr),
                   "--selection", args.selection, "--resume-step", str(args.resume_step),
                   "--timeout", str(args.timeout), "--nccl-timeout", str(args.nccl_timeout)]
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES="0,7", TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1",
                   TORCH_NCCL_ASYNC_ERROR_HANDLING="1", TORCH_NCCL_BLOCKING_WAIT="1", OMP_NUM_THREADS="4")
        emit("config_start", name=name, directory=str(directory), **config)
        started = time.monotonic()
        failure = None
        with (directory / "torchrun.log").open("w") as log:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            try:
                while process.poll() is None:
                    failures = list(directory.glob("FAILED_rank*.json"))
                    if failures:
                        failure = json.loads(failures[0].read_text())
                        kill_process_group(process, directory)
                        break
                    if time.monotonic() - started > args.timeout:
                        failure = {"status": "TIMEOUT", "message": "Hard per-configuration wall timeout"}
                        kill_process_group(process, directory)
                        break
                    time.sleep(1)
            except BaseException:
                kill_process_group(process, directory)
                raise
        result_file = directory / "result.json"
        if process.returncode == 0 and result_file.exists():
            result = json.loads(result_file.read_text())
        else:
            errors = [json.loads(p.read_text()) for p in directory.glob("FAILED_rank*.json")]
            failure = failure or (errors[0] if errors else {"status": "FAILED", "message": "torchrun failed; see log"})
            result = {"status": failure["status"], "error": failure, "rank_errors": errors}
        result.update(config, mode=args.mode, max_padded_tokens_per_microbatch=rows * 8192,
                      exit_code=process.returncode, wall_seconds=time.monotonic() - started, directory=str(directory))
        results.append(result)
        atomic_json(directory / "suite_result.json", result)
        safe = [r for r in results if safe_result(r, args)]
        best = max(safe, key=lambda r: r["questions_per_second"]) if safe else None
        summary = {"status": "IN_PROGRESS", "mode": args.mode, "results": results, "recommendation": best,
                   "recommendation_policy": "highest measured questions/s satisfying reserved-memory and free-memory margins"}
        atomic_json(output / "summary.json", summary)
        emit("config_finished", name=name, status=result["status"],
             questions_per_second=result.get("questions_per_second"),
             max_reserved_fraction=result.get("max_reserved_fraction"),
             min_free_gib=result.get("min_device_free_bytes", 0) / GIB,
             directory=str(directory))
    summary["status"] = "COMPLETE"
    atomic_json(output / "summary.json", summary)
    atomic_json(output / "COMPLETE", {"summary_sha256": sha256_file(output / "summary.json")})
    emit("suite_finished", output=str(output), recommendation=None if best is None else
         {k: best[k] for k in ["rows", "gradient_checkpointing", "questions_per_second", "max_reserved_fraction"]})
    return 0 if best is not None else 2


def run_worker(args):
    # GPU-related imports occur only after explicit execution/worker authorization.
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0,7":
        raise RuntimeError("Only physical GPUs 0 and 7 are allowed")
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "vendor/decider")]
    import numpy as np
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from decider.model import collate
    from decider.train import loss_fn
    from decider_usersim.data import TokenizedQuestions
    from decider_usersim.runtime import (assert_zero_lora, audit_adapter_gradients, epoch_order, load_decision_model,
                                         microbatches, question_loss_weight, validate_item)

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if world != 2 or local_rank not in (0, 1):
        raise ValueError("Benchmark requires exactly two local DDP workers")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is required")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dist.init_process_group("nccl", timeout=timedelta(seconds=args.nccl_timeout))
    emit("worker_initializing", rank=rank, rows=args.rows, gc=args.gc)
    model, loading = load_decision_model(str(args.model.resolve()))
    assert_zero_lora(model)
    if args.gc == "on":
        model.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.lm.gradient_checkpointing_disable()
    if bool(model.lm.is_gradient_checkpointing) != (args.gc == "on"):
        raise RuntimeError("Requested gradient checkpointing state was not applied")
    parameters = [(n, p) for n, p in model.named_parameters()]
    trainable = [p for _, p in parameters if p.requires_grad]
    frozen = [p for _, p in parameters if not p.requires_grad]
    if sum(p.numel() for p in trainable) != 16819200 or sum(p.numel() for p in frozen) != 1881825088:
        raise RuntimeError("Expected exact v8 + r16 LoRA parameter counts")
    if any(p.dtype != torch.bfloat16 for p in frozen if p.is_floating_point()):
        raise RuntimeError("Frozen base parameters must be BF16")
    model.to(device)
    ddp = DistributedDataParallel(model, device_ids=[local_rank], broadcast_buffers=False)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(.9, .95), weight_decay=0.) if args.mode == "train" else None
    ddp.train(args.mode == "train")
    split = "train" if args.mode == "train" else "validation"
    data = TokenizedQuestions(args.data, split)
    longest = np.flatnonzero(data.lengths == 8192)
    per_step = 32 if args.mode == "train" else world * args.rows
    needed = per_step * (args.warmup + args.steps)
    if len(longest) < needed:
        raise RuntimeError("Insufficient distinct real 8192-token rows for requested benchmark")
    step_batches = []
    step_kinds = []
    if args.selection == "all-8k":
        selected = [int(i) for i in longest[:needed]]
        step_batches = [selected[s * per_step:(s + 1) * per_step] for s in range(args.warmup + args.steps)]
        step_kinds = ["all_8192"] * len(step_batches)
    else:
        near = np.flatnonzero((data.lengths >= 8129) & (data.lengths < 8192))
        near = sorted(map(int, near), key=lambda i: (-int(data.lengths[i]), i))
        if len(near) < 8 or args.rows < 2:
            raise ValueError("Need real near-8192 samples and >=2 micro rows for padding pressure")
        # Deliberate stress packing: every microbatch has a real shorter row.
        # Real resume batches below still use the unchanged production sorter.
        for s in range(args.warmup + 1):
            locals_ = []
            for rk in range(world):
                local = []
                for g, start in enumerate(range(0, 16, args.rows)):
                    size = min(args.rows, 16 - start)
                    offset = s * 64 + rk * 16 + start
                    local.extend(map(int, longest[offset:offset + size - 1]))
                    local.append(near[(s * 4 + rk * 2 + g) % len(near)])
                locals_.append(local)
            step_batches.append([locals_[rk][i] for i in range(16) for rk in range(world)])
            step_kinds.append("near8192_padding_pressure")
        order = epoch_order(len(data), args.seed, 0)
        for j in range(args.steps - 1):
            start = (args.resume_step + j) * 32
            batch_indices = order[start:start + 32]
            if len(batch_indices) != 32:
                raise ValueError("Requested actual resume update is not a full global-32 batch")
            step_batches.append(batch_indices)
            step_kinds.append(f"actual_epoch0_update_{args.resume_step + j + 1}")
        selected = [i for batch_indices in step_batches for i in batch_indices]
    indices_hash = hashlib.sha256(np.asarray(selected, dtype="<i8").tobytes()).hexdigest()
    initial_free, total = torch.cuda.mem_get_info(device)
    resident = torch.cuda.memory_allocated(device)
    min_free = initial_free
    max_allocated = max_reserved = 0
    steps = []
    gradient_audit = None
    state_bytes = 0

    def probe():
        nonlocal min_free
        free, actual_total = torch.cuda.mem_get_info(device)
        if actual_total != total:
            raise RuntimeError("GPU capacity changed")
        min_free = min(min_free, free)
        return int(free)

    for step in range(args.warmup + args.steps):
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        global_indices = step_batches[step]
        local = global_indices[rank::world]
        pressure = step_kinds[step] == "near8192_padding_pressure"
        groups = ([local[i:i + args.rows] for i in range(0, len(local), args.rows)] if pressure else
                  list(microbatches(local, data.lengths, args.rows, args.rows * 8192)))
        if sum(map(len, groups)) != len(local):
            raise RuntimeError("Local question accounting error")
        dist.barrier()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        ce_sum = 0.
        actual_tokens = padded_tokens = 0
        micro_shapes = []
        for position, group in enumerate(groups):
            items = [data[i] for i in group]
            for item in items:
                validate_item(item)
            batch = collate(items, model.tok.pad_token_id)
            if args.selection == "all-8k" and batch["input_ids"].shape != (len(group), 8192):
                raise RuntimeError("Benchmark must use actual worst-case 8192-token rows")
            lengths = [len(item["ids"]) for item in items]
            padded_length = int(batch["input_ids"].shape[1])
            padding_rows = sum(length < padded_length for length in lengths)
            if pressure and (padded_length != 8192 or padding_rows < 1):
                raise RuntimeError("Each pressure microbatch must have real padding at padded length 8192")
            actual_tokens += sum(lengths)
            padded_tokens += batch["input_ids"].numel()
            micro_shapes.append({"rows": len(group), "min_actual_length": min(lengths),
                                 "max_actual_length": max(lengths), "padded_length": padded_length,
                                 "padding_rows": padding_rows, "padding_tokens": len(group) * padded_length - sum(lengths)})
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            sync = ddp.no_sync() if optimizer is not None and position < len(groups) - 1 else nullcontext()
            grad_mode = nullcontext() if optimizer is not None else torch.inference_mode()
            with sync, grad_mode:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = ddp(batch)
                    loss, ce = loss_fn(logits, batch["golds"], batch["nopts"], brier_w=0., label_smooth=0.)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite restricted-letter CE")
                probe()
                if optimizer is not None:
                    (loss * question_loss_weight(len(group), len(global_indices), world)).backward()
            ce_sum += float(ce) * len(group)
            probe()
        if optimizer is not None:
            if any(p.grad is not None for p in frozen):
                raise RuntimeError("Frozen base received gradients")
            if any(p.grad is None for p in trainable):
                raise RuntimeError("A trainable LoRA tensor has no gradient")
            if gradient_audit is None:
                gradient_audit = audit_adapter_gradients(model)
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
            optimizer.step()
            if len(optimizer.state) != len(trainable):
                raise RuntimeError("AdamW state missing for a trainable parameter")
            state_bytes = sum(v.numel() * v.element_size() for state in optimizer.state.values()
                              for v in state.values() if torch.is_tensor(v))
            probe()
        else:
            grad_norm = None
        torch.cuda.synchronize(device)
        seconds = time.perf_counter() - started
        allocated = int(torch.cuda.max_memory_allocated(device))
        reserved = int(torch.cuda.max_memory_reserved(device))
        max_allocated = max(max_allocated, allocated)
        max_reserved = max(max_reserved, reserved)
        record = {"step": step, "warmup": step < args.warmup, "seconds": seconds,
                  "selection_kind": step_kinds[step], "global_indices": global_indices,
                  "local_indices": local, "micro_shapes": micro_shapes,
                  "actual_tokens": actual_tokens, "padded_tokens": padded_tokens,
                  "local_questions": len(local), "global_questions": len(global_indices),
                  "micro_rows": list(map(len, groups)),
                  "micro_loss_weights": [question_loss_weight(len(g), len(global_indices), world) for g in groups],
                  "local_ce": ce_sum / len(local), "gradient_norm": None if grad_norm is None else float(grad_norm),
                  "max_memory_allocated": allocated, "max_memory_reserved": reserved,
                  "device_free_bytes": probe(), "device_total_bytes": int(total),
                  "finite_gradients": True if optimizer is not None else None, "frozen_gradient_tensors": 0,
                  "adamw_state_bytes": int(state_bytes)}
        steps.append(record)
        with (args.out / f"rank{rank}.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        emit("worker_step", rank=rank, **record)
    rank_result = {"rank": rank, "physical_gpu": [0, 7][local_rank], "device_name": torch.cuda.get_device_name(device),
                   "torch_version": str(torch.__version__), "cuda_version": torch.version.cuda,
                   "actual_gradient_checkpointing": bool(model.lm.is_gradient_checkpointing),
                   "benchmark_script_sha256": sha256_file(__file__),
                   "runtime_sha256": sha256_file(ROOT / "src/decider_usersim/runtime.py"),
                   "device_total_bytes": int(total), "device_free_before_steps": int(initial_free),
                   "min_device_free_bytes": int(min_free), "resident_allocated_before_steps": int(resident),
                   "max_memory_allocated": max_allocated, "max_memory_reserved": max_reserved,
                   "gradient_audit": gradient_audit, "adamw_state_bytes": int(state_bytes),
                   "selected_indices_sha256": indices_hash, "steps": steps}
    atomic_json(args.out / f"rank{rank}.json", rank_result)
    all_ranks = [None] * world
    dist.all_gather_object(all_ranks, rank_result)
    if rank == 0:
        stable_seconds = [max(r["steps"][i]["seconds"] for r in all_ranks)
                          for i in range(args.warmup, args.warmup + args.steps)]
        mean_seconds = sum(stable_seconds) / len(stable_seconds)
        measured_tokens = sum(sum(r["steps"][i]["actual_tokens"] for r in all_ranks)
                              for i in range(args.warmup, args.warmup + args.steps))
        result = {"status": "PASS", "mode": args.mode, "selection": args.selection,
                  "rows": args.rows, "gradient_checkpointing": args.gc == "on",
                  "world_size": world, "global_train_batch": 32, "actual_questions_per_step": per_step,
                  "max_padded_tokens_per_microbatch": args.rows * 8192, "warmup_steps": args.warmup,
                  "measured_steps": args.steps, "steady_step_seconds": stable_seconds, "mean_step_seconds": mean_seconds,
                  "questions_per_second": per_step / mean_seconds, "tokens_per_second": measured_tokens / sum(stable_seconds),
                  "max_reserved_fraction": max(r["max_memory_reserved"] / r["device_total_bytes"] for r in all_ranks),
                  "min_device_free_bytes": min(r["min_device_free_bytes"] for r in all_ranks),
                  "base_frozen": True, "trainable_parameters": 16819200, "frozen_parameters": 1881825088,
                  "evaluation_excludes_training_optimizer_and_gradients": optimizer is None,
                  "loading_info": loading, "ranks": all_ranks}
        atomic_json(args.out / "result.json", result)
    dist.destroy_process_group()
    return 0


def main():
    args = parse_args()
    if not args.worker:
        return run_suite(args)
    atomic_json(args.out / f"worker_identity_rank{os.environ.get('RANK', '-1')}.json",
                {"pid": os.getpid(), "pgid": os.getpgrp(), "start_ticks": process_start_ticks(os.getpid()),
                 "rank": int(os.environ.get("RANK", "-1"))})
    try:
        return run_worker(args)
    except BaseException as exc:
        # Never wait on a barrier/destroy in an OOM path. torchrun's parent kills
        # siblings; the suite also observes this marker and kills its own PGID.
        status = "OOM" if "out of memory" in str(exc).lower() else "FAILED"
        record = {"status": status, "rank": int(os.environ.get("RANK", "-1")),
                  "exception": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        atomic_json(args.out / f"FAILED_rank{record['rank']}.json", record)
        emit("worker_failed", **record)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(86 if status == "OOM" else 1)


if __name__ == "__main__":
    raise SystemExit(main())
