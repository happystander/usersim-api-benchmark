#!/usr/bin/env python3
"""Frozen native-option benchmark evaluation; independent of training state.

Run with Python or torchrun. Ranks independently score index % WORLD_SIZE;
there is no DDP, optimizer, backward, or write to the model/checkpoint directory.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import fcntl
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import traceback
from types import MethodType, SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
FAILURE_DIRECTORY = None
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "vendor" / "decider"))

INSTRUCTIONS = {
    "mmlu": "Which option is correct?",
    "arc_challenge": "Which option correctly answers the question?",
    "arc_easy": "Which option correctly answers the question?",
    "hellaswag": "Which ending is the most plausible continuation?",
    "piqa": "Which solution is the correct way to achieve the goal?",
    "winogrande": "Which option correctly fills the blank (_)?",
}
PROTOCOL = {
    "name": "decider_native_canonical_mcq_v1", "temperature": 1.0,
    "decision": "argmax; ties choose first canonical option", "few_shot_examples": 0,
    "layout": "plain state_first", "context": "full raw question, without truncation",
    "option_order": "source canonical; no shuffle; raw option text",
    "instructions": INSTRUCTIONS, "answer_slot": "upstream prompt.build final Answer: (",
    "scoring": "restricted native letter logits, BF16 linear output then FP32 log_softmax",
    "nll": "question-weighted mean negative log probability; no clipping",
    "macro_f1": "canonical option-position classes 0..max_options-1; zero division = 0",
    "subject_macro_accuracy": "unweighted mean accuracy across subjects in that benchmark",
    "not_lm_eval": "Not completion-likelihood/acc_norm or a leaderboard-compatible few-shot protocol",
    "calibration": "none; released serving temperature is explicitly overridden to 1",
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("w") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n"); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def read_questions(paths):
    rows, sources, seen = [], [], set()
    for path in paths:
        path = Path(path).resolve(); n = 0
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                if (not isinstance(row.get("id"), str) or not row["id"]
                        or row["id"] in seen or row.get("benchmark") not in INSTRUCTIONS
                        or not isinstance(row.get("subject"), str)
                        or not isinstance(row.get("question"), str) or not row["question"].strip()
                        or not isinstance(row.get("options"), list) or not 2 <= len(row["options"]) <= 255
                        or any(not isinstance(x, str) or not x.strip() for x in row["options"])
                        or type(row.get("answer_index")) is not int
                        or not 0 <= row["answer_index"] < len(row["options"])
                        or not isinstance(row.get("metadata"), dict)):
                    raise ValueError(f"Invalid/duplicate fixed benchmark row in {path}:{n + 1}")
                overlap = row["metadata"].get("overlap_with_auxiliary_train_10k")
                if overlap is not None and type(overlap) is not bool:
                    raise ValueError("Overlap flags must be boolean when supplied")
                seen.add(row["id"]); row = dict(row, index=len(rows)); rows.append(row); n += 1
        if not n:
            raise ValueError(f"Empty benchmark file: {path}")
        entry = {"path": str(path), "sha256": digest(path), "n_questions": n}
        manifest = path.with_suffix(".manifest.json")
        if manifest.exists():
            entry["manifest"] = {"path": str(manifest), "sha256": digest(manifest),
                                 "contents": json.loads(manifest.read_text())}
        sources.append(entry)
    return rows, sources


class CanonicalOptions:
    def shuffle(self, values):
        pass

    def sample(self, values, count):
        raise ValueError("Option subsampling is forbidden")


def encode_question(row, tokenizer, max_length):
    from decider.prompt import build, MAX_OPTIONS
    context = "Context:\n" + row["question"]
    context_length = len(tokenizer.encode(context, add_special_tokens=False))
    q = SimpleNamespace(text=INSTRUCTIONS[row["benchmark"]], options=row["options"],
                        gold=row["answer_index"])
    item = build(SimpleNamespace(context=row["question"], qs=[q]), tokenizer,
                 rng=CanonicalOptions(), max_options=MAX_OPTIONS,
                 max_ctx_tokens=context_length, layout="state_first", chat=None)
    k = len(row["options"])
    if (item["perms"] != [list(range(k))] or item["golds"] != [row["answer_index"]]
            or item["slots"] != [len(item["ids"]) - 1] or item["nopts"] != [k]):
        raise ValueError("Native single-slot canonical contract changed")
    if len(item["ids"]) > max_length:
        raise ValueError(f"{row['id']} has {len(item['ids'])} tokens > {max_length}; refusing truncation")
    item.update(task=row["benchmark"], ex_id=row["id"])
    return item


def model_identity(model_path, adapter_path, lock_path):
    model_path = Path(model_path).resolve(); lock_path = Path(lock_path).resolve()
    lock = json.loads(lock_path.read_text()); files = {}
    for name, info in lock["files"].items():
        path = model_path / name
        actual = digest(path)
        if actual != info["sha256"]:
            raise ValueError(f"Pinned released model hash mismatch: {path}")
        files[name] = actual
    cfg = json.loads((model_path / "decider_config.json").read_text())
    if cfg.get("layout", "plain") != "plain" or cfg.get("chat_template") is True:
        raise ValueError("This protocol requires the released plain-layout model")
    base = {"path": str(model_path), "repo_id": lock["repo_id"], "revision": lock["revision"],
            "version": cfg.get("version"), "model_lock_path": str(lock_path),
            "model_lock_sha256": digest(lock_path), "files_sha256": files}
    adapter = None
    if adapter_path:
        path = Path(adapter_path).resolve()
        if not (path / "COMPLETE").is_file():
            raise ValueError("Only COMPLETE training adapter checkpoints can be evaluated")
        saved = json.loads((path / "run_config.json").read_text())
        expected = {"config_sha256": files["config.json"],
                    "decider_config.json_sha256": files["decider_config.json"],
                    "model_lock_sha256": base["model_lock_sha256"]}
        if any(saved["model_identity"].get(k) != v for k, v in expected.items()):
            raise ValueError("Adapter was not trained from this pinned base")
        ac = json.loads((path / "adapter_config.json").read_text())
        if ac.get("peft_type") != "LORA" or ac.get("modules_to_save") or ac.get("bias") != "none":
            raise ValueError("Expected LoRA-only adaptation of the frozen released base")
        names = ["adapter_model.safetensors", "adapter_config.json", "run_config.json",
                 "progress.json", "COMPLETE"]
        adapter = {"path": str(path), "files_sha256": {n: digest(path / n) for n in names},
                   "progress": json.loads((path / "progress.json").read_text()), "config": ac}
    return base, adapter


def load_model(model_path, adapter_path):
    """Checked base loading; optional frozen PEFT adapter, no random LoRA on base."""
    import torch
    from decider.model import DecisionModel
    from decider.prompt import letter_ids
    from decider_usersim.runtime import json_safe, native_slot_logits
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    model = DecisionModel.__new__(DecisionModel); torch.nn.Module.__init__(model)
    model.tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model.lm, info = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, local_files_only=True, output_loading_info=True)
    info = json_safe(info)
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Incomplete base loading: {info}")
    if getattr(model.lm.config, "tie_word_embeddings", False):
        if model.lm.get_input_embeddings().weight.data_ptr() != model.lm.get_output_embeddings().weight.data_ptr():
            raise ValueError("Released embedding/head must be tied")
    model.lm.config.use_cache = False
    if adapter_path:
        from peft import PeftModel, get_peft_model_state_dict
        from safetensors.torch import load_file
        model.lm = PeftModel.from_pretrained(model.lm, adapter_path, is_trainable=False)
        saved = load_file(str(Path(adapter_path) / "adapter_model.safetensors"), device="cpu")
        loaded = get_peft_model_state_dict(model.lm)
        if saved.keys() != loaded.keys() or any(not torch.equal(v, loaded[k].cpu()) for k, v in saved.items()):
            raise ValueError("Loaded adapter tensors differ from the complete checkpoint")
        info["adapter_tensors_exactly_verified"] = len(saved)
    else:
        info["released_base_without_adapter"] = True
    model.register_buffer("letters", torch.tensor(letter_ids(model.tok)), persistent=False)
    model.slot_logits = MethodType(native_slot_logits, model)
    model.lm.gradient_checkpointing_disable()
    model.requires_grad_(False); model.eval()
    if model.tok.pad_token_id is None:
        if model.tok.eos_token_id is None:
            raise ValueError("Tokenizer needs a pad or EOS token")
        model.tok.pad_token = model.tok.eos_token
    return model, info


def metrics(rows):
    """Independent MCQ metrics; option positions are classes, including absent ones."""
    if not rows:
        return {"n_questions": 0, "accuracy": None, "nll": None, "macro_f1": None}
    k = max(len(r["probabilities"]) for r in rows)
    matrix = [[0] * k for _ in range(k)]
    for r in rows:
        matrix[r["answer_index"]][r["prediction"]] += 1
    f1 = []
    for c in range(k):
        denominator = sum(matrix[c]) + sum(row[c] for row in matrix)
        f1.append(2 * matrix[c][c] / denominator if denominator else 0.0)
    return {"n_questions": len(rows), "correct": sum(matrix[c][c] for c in range(k)),
            "accuracy": sum(matrix[c][c] for c in range(k)) / len(rows),
            "nll": math.fsum(r["nll"] for r in rows) / len(rows),
            "macro_f1": math.fsum(f1) / k, "confusion_matrix": matrix,
            "uniform_random_expected_accuracy": math.fsum(1 / len(r["probabilities"]) for r in rows) / len(rows)}


def summarize(rows):
    by_subject = defaultdict(list)
    for r in rows:
        by_subject[r["subject"]].append(r)
    subjects = {key: metrics(value) for key, value in sorted(by_subject.items())}
    result = {**metrics(rows), "subjects": subjects,
              "subject_macro_accuracy": math.fsum(x["accuracy"] for x in subjects.values()) / len(subjects)}
    if all(type(r["metadata"].get("overlap_with_auxiliary_train_10k")) is bool for r in rows):
        clean = [r for r in rows if not r["metadata"]["overlap_with_auxiliary_train_10k"]]
        result["known_auxiliary_train_nonoverlap"] = metrics(clean)
        result["known_auxiliary_train_nonoverlap"]["excluded_questions"] = len(rows) - len(clean)
        result["known_auxiliary_train_nonoverlap"]["limitation"] = "Only the provided training-MMLU overlap flag; not proof against released-model pretraining contamination"
    return result


def validate_prediction(record, row):
    for key in ("index", "id", "benchmark", "subject", "answer_index", "metadata"):
        if record.get(key) != row[key]:
            raise ValueError(f"Recovered prediction identity mismatch: {key}")
    p, z = record.get("probabilities", []), record.get("logits", [])
    if (len(p) != len(row["options"]) or len(z) != len(p) or not p
            or not all(math.isfinite(v) for v in p + z)
            or any(v < 0 or v > 1 for v in p) or abs(math.fsum(p) - 1) > 1e-5):
        raise ValueError("Recovered prediction has invalid logits/probabilities")
    predicted = max(range(len(p)), key=p.__getitem__)
    shifted = [x - max(z) for x in z]; logden = math.log(math.fsum(math.exp(x) for x in shifted))
    expected_nll = logden - shifted[row["answer_index"]]
    if (record.get("prediction") != predicted or record.get("correct") != (predicted == row["answer_index"])
            or not math.isfinite(record.get("nll", math.nan))
            or abs(record["nll"] - expected_nll) > 2e-5
            or any(abs(p[i] - math.exp(shifted[i] - logden)) > 2e-6 for i in range(len(p)))):
        raise ValueError("Recovered prediction decision/probability/NLL mismatch")


def recover_journal(path, expected, resume):
    """Only an interrupted final unterminated line is discarded; other damage fails."""
    path = Path(path); records = {}
    if not path.exists():
        return records
    if not resume:
        raise FileExistsError(f"Existing journal requires --resume: {path}")
    with path.open("r+b") as f:
        while True:
            start = f.tell(); line = f.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                f.truncate(start); f.flush(); os.fsync(f.fileno()); break
            value = json.loads(line); index = value["index"]
            if index not in expected or index in records:
                raise ValueError("Recovered journal contains duplicate/unassigned question")
            validate_prediction(value, expected[index]); records[index] = value
    return records


def write_predictions(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def split_on_oom(indices, score, on_oom):
    """Retry only OOM, shrinking this batch; a singleton OOM is a real failure."""
    try:
        return score(indices)
    except Exception as error:
        import torch
        if not isinstance(error, torch.cuda.OutOfMemoryError) or len(indices) == 1:
            raise
    # The failing frame/traceback is released before clearing allocator caches.
    gc.collect()
    on_oom(len(indices))
    mid = len(indices) // 2
    return split_on_oom(indices[:mid], score, on_oom) + split_on_oom(indices[mid:], score, on_oom)


def wait_for(path, stopped, timeout=21600):
    start = time.monotonic()
    while not Path(path).exists():
        if stopped():
            raise KeyboardInterrupt("Stop requested at evaluation boundary")
        if time.monotonic() - start > timeout:
            raise TimeoutError(f"Timed out waiting for peer artifact: {path}")
        time.sleep(.25)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", nargs="+", required=True, help="Fixed benchmark JSONL files; MMLU always runs first")
    p.add_argument("--model", required=True); p.add_argument("--adapter")
    p.add_argument("--model-lock", default=str(ROOT / "configs/decider_model_lock.json"))
    p.add_argument("--out", required=True); p.add_argument("--resume", action="store_true")
    p.add_argument("--max-length", type=int, default=8192)
    p.add_argument("--micro-max-rows", type=int, default=32)
    p.add_argument("--micro-max-tokens", type=int, default=65536)
    p.add_argument("--log-every", type=int, default=200)
    args = p.parse_args(argv)
    if min(args.max_length, args.micro_max_rows, args.log_every) < 1 or args.micro_max_tokens < 64:
        p.error("Positive length/row/log limits and at least 64 microbatch tokens are required")
    return args


def main(argv=None):
    global FAILURE_DIRECTORY
    args = parse_args(argv)
    rank, world, local_rank = (int(os.environ.get(k, d)) for k, d in
                               (("RANK", "0"), ("WORLD_SIZE", "1"), ("LOCAL_RANK", "0")))
    if not 0 <= rank < world:
        raise ValueError("Invalid torchrun rank")
    out = Path(args.out).resolve()
    protected = [Path(args.model).resolve()] + [Path(p).resolve().parent for p in args.data]
    if args.adapter:
        ap = Path(args.adapter).resolve()
        protected.append(ap.parents[1] if ap.parent.name == "checkpoints" else ap)
    if any(out == p or p in out.parents for p in protected):
        raise ValueError("Evaluation output must be outside model/data/training directories")
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / f".rank{rank}.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    FAILURE_DIRECTORY = out
    stop = [False]
    def request_stop(*_): stop[0] = True
    signal.signal(signal.SIGTERM, request_stop); signal.signal(signal.SIGINT, request_stop)
    log_file = (out / f"events.rank{rank}.jsonl").open("a", buffering=1)
    def log(event, **values):
        line = json.dumps({"time": datetime.now().astimezone().isoformat(), "pid": os.getpid(),
                           "rank": rank, "world_size": world, "event": event, **values}, allow_nan=False)
        print(line, flush=True); log_file.write(line + "\n")
    log("preflight_start")
    rows, sources = read_questions(args.data)
    base, adapter = model_identity(args.model, args.adapter, args.model_lock)
    config = {"schema_version": 1, "sources": sources, "base": base, "adapter": adapter,
              "protocol": PROTOCOL, "n_questions": len(rows), "world_size": world,
              "max_length": args.max_length, "micro_max_rows": args.micro_max_rows,
              "micro_max_tokens": args.micro_max_tokens,
              "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in
                  (Path(__file__), ROOT / "src/decider_usersim/runtime.py",
                   ROOT / "vendor/decider/decider/prompt.py", ROOT / "vendor/decider/decider/model.py")},
              "packages": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft")}}
    fingerprint = json_hash(config); config_path = out / "run_config.json"
    if rank == 0:
        if config_path.exists():
            if not args.resume or json.loads(config_path.read_text()) != config:
                raise ValueError("Existing output requires --resume with identical model/input/protocol/source configuration")
        else:
            if args.resume:
                raise ValueError("--resume requires an existing run_config.json")
            atomic_json(config_path, config)
    wait_for(config_path, lambda: stop[0])
    if json.loads(config_path.read_text()) != config:
        raise ValueError("Rank configuration differs from persisted configuration")
    if (out / "COMPLETE").exists():
        done = json.loads((out / "COMPLETE").read_text())
        if not args.resume or done["config_sha256"] != fingerprint:
            raise ValueError("Existing completion marker mismatch")
        for name in ("metrics.json", "predictions.jsonl"):
            if digest(out / name) != done["files_sha256"][name]:
                raise ValueError("Completed evaluation artifact changed")
        log("already_complete"); return
    if args.resume:
        for name in (f"FAILED_rank{rank}.json", f"STOPPED_rank{rank}.json"):
            p = out / name
            if p.exists(): p.rename(p.with_name(p.name + f".previous.{time.time_ns()}"))
    import torch
    from decider.model import collate
    from decider_usersim.runtime import microbatches
    if not torch.cuda.is_available():
        raise RuntimeError("Production benchmark evaluation requires CUDA; unit tests run CPU-only")
    torch.cuda.set_device(local_rank)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Native BF16 support is required")
    device = torch.device("cuda", local_rank)
    log("model_loading", adapter=bool(adapter))
    model, loading = load_model(args.model, args.adapter)
    model.to(device); model.eval()
    assert all(not p.requires_grad for p in model.parameters()) and all(not m.training for m in model.modules())
    atomic_json(out / f"loading_info.rank{rank}.json", loading)
    log("model_ready", total_parameters=sum(p.numel() for p in model.parameters()), trainable_parameters=0)
    tasks = sorted({r["benchmark"] for r in rows}, key=lambda k: (k != "mmlu", list(INSTRUCTIONS).index(k)))
    (out / "shards").mkdir(exist_ok=True); (out / "tasks").mkdir(exist_ok=True)
    all_results = []; began = time.monotonic()
    for task in tasks:
        task_rows = [r for r in rows if r["benchmark"] == task]
        local = {r["index"]: r for r in task_rows if r["index"] % world == rank}
        journal = out / "shards" / f"{task}.rank{rank}.jsonl"
        restored = recover_journal(journal, local, args.resume)
        items = {i: encode_question(row, model.tok, args.max_length) for i, row in local.items() if i not in restored}
        lengths = {i: len(item["ids"]) for i, item in items.items()}
        log("task_start", benchmark=task, local_total=len(local), global_total=len(task_rows), restored=len(restored))
        def score(indices):
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in
                     collate([items[i] for i in indices], model.tok.pad_token_id).items()}
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(batch).float()
            logp = torch.log_softmax(logits, dim=-1)
            result = []
            for offset, index in enumerate(indices):
                row = local[index]; k = len(row["options"])
                probs = logp[offset, :k].exp().cpu().tolist(); z = logits[offset, :k].cpu().tolist()
                pred = max(range(k), key=probs.__getitem__)
                record = {name: row[name] for name in ("index", "id", "benchmark", "subject", "answer_index", "metadata")}
                record.update(prediction=pred, correct=pred == row["answer_index"], probabilities=probs,
                              logits=z, nll=-logp[offset, row["answer_index"]].item(), n_tokens=len(items[index]["ids"]),
                              input_ids_sha256=json_hash(items[index]["ids"]))
                validate_prediction(record, row); result.append(record)
            return result
        def oom(size):
            torch.cuda.empty_cache(); log("oom_batch_split", benchmark=task, rows=size, next_rows=(size + 1) // 2)
        next_log = len(restored) + args.log_every
        with journal.open("a") as stream:
            for indices in microbatches(list(items), lengths, args.micro_max_rows, args.micro_max_tokens):
                if stop[0]:
                    atomic_json(out / f"STOPPED_rank{rank}.json", {"benchmark": task, "completed_local": len(restored)})
                    raise KeyboardInterrupt("Stop requested at completed microbatch boundary")
                predictions = split_on_oom(indices, score, oom)
                for record in predictions:
                    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                    restored[record["index"]] = record
                stream.flush(); os.fsync(stream.fileno())
                if len(restored) >= next_log or len(restored) == len(local):
                    log("progress", benchmark=task, completed_local=len(restored), expected_local=len(local),
                        expected_global=len(task_rows), elapsed_s=time.monotonic() - began,
                        allocated_gib=torch.cuda.memory_allocated() / 2**30,
                        reserved_gib=torch.cuda.memory_reserved() / 2**30)
                    next_log = len(restored) + args.log_every
        if len(restored) != len(local): raise ValueError("Incomplete local benchmark coverage")
        atomic_json(journal.with_suffix(".COMPLETE.json"), {"config_sha256": fingerprint,
                    "n_questions": len(restored), "sha256": digest(journal)})
        if rank == 0:
            merged = []
            for peer in range(world):
                pp = out / "shards" / f"{task}.rank{peer}.jsonl"; marker = pp.with_suffix(".COMPLETE.json")
                wait_for(marker, lambda: stop[0]); done = json.loads(marker.read_text())
                if done["config_sha256"] != fingerprint or done["sha256"] != digest(pp):
                    raise ValueError("Peer completed shard provenance mismatch")
                peer_expected = {r["index"]: r for r in task_rows if r["index"] % world == peer}
                peer_rows = recover_journal(pp, peer_expected, True)
                if len(peer_rows) != len(peer_expected) or len(peer_rows) != done["n_questions"]:
                    raise ValueError("Peer benchmark coverage mismatch")
                merged.extend(peer_rows.values())
            merged.sort(key=lambda r: r["index"])
            if len(merged) != len(task_rows) or len({r["index"] for r in merged}) != len(task_rows):
                raise ValueError("Merged task coverage mismatch")
            result = {"benchmark": task, "config_sha256": fingerprint, "protocol": PROTOCOL, **summarize(merged)}
            write_predictions(out / "tasks" / f"{task}.predictions.jsonl", merged)
            atomic_json(out / "tasks" / f"{task}.metrics.json", result)
            atomic_json(out / "tasks" / f"{task}.COMPLETE", {"config_sha256": fingerprint, "n_questions": len(merged)})
            all_results.extend(merged)
            log("task_complete", benchmark=task, n_questions=len(merged), accuracy=result["accuracy"],
                subject_macro_accuracy=result["subject_macro_accuracy"], nll=result["nll"], macro_f1=result["macro_f1"])
        del items, restored
        gc.collect(); torch.cuda.empty_cache()
    if rank == 0:
        all_results.sort(key=lambda r: r["index"])
        if [r["index"] for r in all_results] != list(range(len(rows))):
            raise ValueError("Final suite missing or repeated question")
        task_metrics = {task: json.loads((out / "tasks" / f"{task}.metrics.json").read_text()) for task in tasks}
        result = {"config_sha256": fingerprint, "protocol": PROTOCOL, "base": base, "adapter": adapter,
                  "n_questions": len(rows), "overall": metrics(all_results), "benchmarks": task_metrics,
                  "elapsed_s": time.monotonic() - began, "completed_at": datetime.now().astimezone().isoformat()}
        write_predictions(out / "predictions.jsonl", all_results); atomic_json(out / "metrics.json", result)
        atomic_json(out / "COMPLETE", {"config_sha256": fingerprint, "n_questions": len(rows),
                    "files_sha256": {name: digest(out / name) for name in ("metrics.json", "predictions.jsonl")}})
        log("evaluation_complete", n_questions=len(rows), accuracy=result["overall"]["accuracy"], nll=result["overall"]["nll"])


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException as error:
        traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush()
        try:
            if FAILURE_DIRECTORY is None:
                raise RuntimeError("No validated output directory")
            rank = int(os.environ.get("RANK", "0"))
            name = "STOPPED" if isinstance(error, KeyboardInterrupt) else "FAILED"
            atomic_json(FAILURE_DIRECTORY / f"{name}_rank{rank}.json",
                        {"time": datetime.now().astimezone().isoformat(), "pid": os.getpid(), "error": repr(error),
                         "traceback": traceback.format_exc()})
        except BaseException:
            pass
        os._exit(130 if isinstance(error, KeyboardInterrupt) else 1)
