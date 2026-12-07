#!/usr/bin/env python3
"""Generate on the frozen 16,495-question pack, then score separately on CPU."""

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from prepare_wmg8b import PROTOCOL, model_config
from strict_selection_parser import parse_selection
from train_qwen3_8b import SCHEMA, atomic_json, digest, file_sha, parse_json, require, verify_model_identity


PACK_SHA = "1df6ecbe2b26d717db8991b4cf742785a061843866c89ed3d9d0fb14feac02d2"
PACK_RAW_SHA = "05fb891066e5664df87ccaa98b0d7c17b51e3d4e1fd0e9512b1c189aa5ed092b"
UIDS_SHA = "76b9e3cff667aa72466301b3f336168ea7460a86d436b74555d2c843ec4093c7"
LABEL_SHA = "732706f95ba82b4cceb77324ae58d8c97638b9d2e9e953a5677bcee9fbfb190f"
COUNTS = {"amazon_books": 2985, "amazon_movies": 3510, "google_local_2021_new_york": 10000}
N = 16_495
PACK_FIELDS = {"schema", "row_uid", "domain", "input_row_sha256", "prompt", "prompt_tokens"}
GEN = {"max_model_len": 8704, "max_new_tokens": 512, "batch": 16, "seed": 42,
       "temperature": 0.0, "top_p": 1.0, "tp": 1, "enable_prefix_caching": True}


def read(path):
    return parse_json(path.read_text())


def read_pack(path, include_prompts=False):
    require(file_sha(path) == PACK_SHA, "Evaluation prompt archive differs from the fixed test cohort")
    seen, counts, uncompressed, rows = set(), Counter(), hashlib.sha256(), []
    with gzip.open(path, "rb") as f:
        for line in f:
            uncompressed.update(line)
            row = parse_json(line.decode())
            require(set(row) == PACK_FIELDS and row["schema"] == "wmg_shortthink_portable_prompt_v1"
                    and row["row_uid"] not in seen and 0 < row["prompt_tokens"] <= 8192,
                    "Unexpected, duplicate or oversized prompt row")
            require(row["prompt"].endswith("<|im_start|>assistant\n"), "Original native-thinking generation marker absent")
            seen.add(row["row_uid"])
            counts[row["domain"]] += 1
            if not include_prompts:
                del row["prompt"]
            rows.append(row)
    require(len(rows) == N and dict(counts) == COUNTS and uncompressed.hexdigest() == PACK_RAW_SHA
            and digest([r["row_uid"] for r in rows]) == UIDS_SHA, "Full fixed cohort does not match its seal")
    return rows


def model_identity(model, base):
    protocol = read(PROTOCOL)
    base_cfg = model_config(base, protocol)
    verified = verify_model_identity(base_cfg)
    if model == base:
        return {"endpoint": 0, "base_sha256": verified["verified_files_sha256"]}
    endpoint = read(model / "protocol_endpoint.json")
    binding = read(model.parent / "run_binding.json")
    cfg = read(model.parent / "resolved_config.json")
    step = endpoint["optimizer_step"]
    require(step in protocol["reported_optimizer_endpoints"] and model.name == f"checkpoint-{step}"
            and endpoint["schema"] == "wmg_grpo_checkpoint_endpoint_v1"
            and digest(binding) == endpoint["binding_sha256"] and cfg["schema"] == SCHEMA
            and cfg["run_type"] == "production"
            and binding["student_identity"]["files_sha256"] == base_cfg["model_identity"]["files_sha256"],
            "Only registered full Qwen3-8B endpoints can be evaluated")
    require(all(cfg[k] == v for k, v in protocol["shared_training_settings"].items()),
            "This endpoint used another training recipe")
    require(binding["teacher_identity"] == cfg["teacher_identity"]
            and binding["reward_cache_sha256"] == cfg["reward_cache_sha256"], "Endpoint teacher binding differs")
    pins = endpoint["files_sha256"]
    index = model / "model.safetensors.index.json"
    weights = set(read(index)["weight_map"].values()) if index.exists() else {"model.safetensors"}
    require(weights and all(name.endswith(".safetensors") and "adapter" not in name for name in weights),
            "Full HF checkpoint required")
    names = {*weights, "config.json"}
    if index.exists():
        names.add(index.name)
    for name in names:
        path = (model / name).resolve()
        require(path.is_relative_to(model) and name in pins and file_sha(path) == pins[name],
                f"Endpoint inference bytes differ: {name}")
    return {"endpoint": step, "teacher_kind": cfg["teacher_kind"], "endpoint_sha256": file_sha(model / "protocol_endpoint.json"),
            "inference_sha256": {name: pins[name] for name in sorted(names)},
            "binding_sha256": endpoint["binding_sha256"]}


@contextmanager
def output_lock(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "lease.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _prohibit_label_files(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        name = Path(os.fsdecode(args[0])).name
        if name.startswith("labels.") or name in ("gold.bin", "golds.bin"):
            raise PermissionError("Generation workers do not read test labels")


def validate_prediction(rec, row, identity):
    require(all(rec[k] == row[k] for k in ("row_uid", "domain", "input_row_sha256", "prompt_tokens"))
            and rec["identity_sha256"] == identity and rec["test_labels_read"] is False
            and rec["selection"] == parse_selection(rec["raw_text"]) and 0 <= rec["completion_tokens"] <= 512,
            "Prediction does not bind to this protocol and row")


def existing_predictions(path, rows, identity, resume):
    if not path.exists():
        return 0
    require(resume, "Existing generation needs --resume")
    count = 0
    with path.open("rb+") as f:
        while line := f.readline():
            if not line.endswith(b"\n"):
                f.truncate(f.tell() - len(line))
                break
            require(count < len(rows), "Prediction journal exceeds fixed cohort")
            validate_prediction(parse_json(line.decode()), rows[count], identity)
            count += 1
    return count


def generate_worker(a):
    sys.addaudithook(_prohibit_label_files)
    rows = read_pack(a.prompts, include_prompts=True)
    identity = {"model": model_identity(a.model, a.base_model), "protocol_sha256": file_sha(PROTOCOL),
                "pack_sha256": PACK_SHA, "runtime": GEN, "gpu_memory_utilization": a.mem,
                "parser_sha256": file_sha(Path(__file__).with_name("strict_selection_parser.py"))}
    key = digest(identity)
    config = a.out / "run_config.json"
    if config.exists():
        require(a.resume and read(config) == identity, "Existing generation config differs")
    else:
        atomic_json(config, identity)
    predictions = a.out / "predictions.jsonl"
    offset = existing_predictions(predictions, rows, key, a.resume)
    if offset < N:
        from importlib.metadata import version
        require(version("vllm") == "0.11.0", "Use the recorded 0.11.0 vLLM inference environment")
        from vllm import LLM, SamplingParams

        llm = LLM(model=str(a.model), tokenizer=str(a.base_model), dtype="bfloat16", trust_remote_code=False,
                  tensor_parallel_size=GEN["tp"], max_model_len=GEN["max_model_len"], seed=GEN["seed"],
                  gpu_memory_utilization=a.mem, enforce_eager=True, max_num_seqs=GEN["batch"],
                  max_num_batched_tokens=32768, enable_sleep_mode=False, enable_prefix_caching=True)
        params = SamplingParams(temperature=GEN["temperature"], top_p=GEN["top_p"], n=1,
                                seed=GEN["seed"], max_tokens=GEN["max_new_tokens"])
        with predictions.open("a") as f:
            for start in range(offset, N, GEN["batch"]):
                batch = rows[start:start + GEN["batch"]]
                results = llm.generate([r["prompt"] for r in batch], params, use_tqdm=False)
                for row, result in zip(batch, results, strict=True):
                    require(len(result.prompt_token_ids) == row["prompt_tokens"], "Unexpected test prompt token count")
                    answer, = result.outputs
                    data = {k: row[k] for k in ("row_uid", "domain", "input_row_sha256", "prompt_tokens")}
                    data.update(raw_text=answer.text, selection=parse_selection(answer.text),
                                completion_tokens=len(answer.token_ids), finish_reason=answer.finish_reason,
                                identity_sha256=key, test_labels_read=False)
                    f.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")
                f.flush()
                print(json.dumps({"generated": start + len(batch), "total": N}), flush=True)
            os.fsync(f.fileno())
    atomic_json(a.out / "COMPLETE.json", {"status": "PASS", "n_questions": N, "identity_sha256": key,
                "config_sha256": file_sha(config), "predictions_sha256": file_sha(predictions),
                "test_labels_read": False})


def launch_generation(a):
    with output_lock(a.out):
        result = a.out / "EXIT.json"
        require(not result.exists() or read(result)["exit_code"] != 0 or a.resume, "Evaluation already finished")
        argv = [sys.executable, "-B", str(Path(__file__).resolve()), "_worker", "--prompts", str(a.prompts),
                "--model", str(a.model), "--base-model", str(a.base_model), "--out", str(a.out), "--mem", str(a.mem)]
        if a.resume:
            argv.append("--resume")
        env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(a.gpu),
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
        rc = subprocess.run(argv, env=env, check=False).returncode
        seal = a.out / "COMPLETE.json"
        atomic_json(result, {"exit_code": rc, "complete_sha256": file_sha(seal) if rc == 0 and seal.is_file() else None})
    return rc


def metrics(pairs):
    n = len(pairs)
    by_class = {}
    for cls in "ABCD":
        tp = sum(y == cls and p == cls for y, p in pairs)
        fp = sum(y != cls and p == cls for y, p in pairs)
        fn = sum(y == cls and p != cls for y, p in pairs)
        by_class[cls] = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return {"n": n, "accuracy": sum(y == p for y, p in pairs) / n,
            "macro_f1": sum(by_class.values()) / 4, "f1_by_answer_position": by_class,
            "invalid": sum(p is None for _, p in pairs)}


def score(a):
    rows = read_pack(a.prompts)
    seal_path = a.predictions / "COMPLETE.json"
    exit_proof = read(a.predictions / "EXIT.json")
    require(exit_proof["exit_code"] == 0 and exit_proof["complete_sha256"] == file_sha(seal_path),
            "Natural EXIT0 from the matching generation is required")
    seal = read(seal_path)
    config = a.predictions / "run_config.json"
    preds = a.predictions / "predictions.jsonl"
    require(seal["status"] == "PASS" and seal["n_questions"] == N and seal["test_labels_read"] is False
            and seal["config_sha256"] == file_sha(config) and seal["predictions_sha256"] == file_sha(preds)
            and seal["identity_sha256"] == digest(read(config)), "Evaluation seal differs")
    require(file_sha(a.labels) == LABEL_SHA, "Only the canonical held-out MCQ labels can be used")
    labels = {}
    with a.labels.open() as f:
        for line in f:
            row = parse_json(line)
            uid, domain, idx = row["row_uid"], row["domain"], row["correct_index"]
            require(uid not in labels and row["split"] == "test" and type(idx) is int and 0 <= idx < 4,
                    "Unexpected duplicate, split or target label")
            labels[uid] = (domain, "ABCD"[idx])
    require(set(labels) == {r["row_uid"] for r in rows}, "Test label UID set differs")
    groups = {domain: [] for domain in COUNTS}
    pool = []
    with preds.open() as f:
        for row, line in zip(rows, f, strict=True):
            rec = parse_json(line)
            validate_prediction(rec, row, seal["identity_sha256"])
            domain, truth = labels[row["row_uid"]]
            require(domain == row["domain"], "Test label domain differs")
            pair = (truth, rec["selection"])
            groups[domain].append(pair)
            pool.append(pair)
    require(not a.out.exists(), "Refusing to replace existing metrics")
    atomic_json(a.out, {"n_questions": N, "overall": metrics(pool), "domains": {d: metrics(v) for d, v in groups.items()},
                "prediction_seal_sha256": file_sha(seal_path), "labels_sha256": LABEL_SHA,
                "scorer_sha256": file_sha(__file__), "test_cohort_pack_sha256": PACK_SHA})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for command in ("check", "generate", "_worker", "score"):
        cp = sub.add_parser(command)
        cp.add_argument("--prompts", type=Path, required=True)
        if command in ("generate", "_worker"):
            cp.add_argument("--model", type=Path, required=True)
            cp.add_argument("--base-model", type=Path, required=True, help="Pinned Qwen3-8B initialization and tokenizer")
            cp.add_argument("--out", type=Path, required=True)
            cp.add_argument("--mem", type=float, default=.8)
            cp.add_argument("--resume", action="store_true")
        if command == "generate":
            cp.add_argument("--gpu", type=int, required=True)
        if command == "score":
            cp.add_argument("--labels", type=Path, required=True)
            cp.add_argument("--predictions", type=Path, required=True)
            cp.add_argument("--out", type=Path, required=True, help="Metrics JSON path")
    a = p.parse_args()
    for key, value in vars(a).items():
        if isinstance(value, Path):
            setattr(a, key, value.resolve())
    if a.command == "generate":
        require(a.gpu >= 0 and 0 < a.mem < 1, "Invalid device or memory fraction")
        return launch_generation(a)
    if a.command == "_worker":
        generate_worker(a)
    elif a.command == "score":
        score(a)
    else:
        rows = read_pack(a.prompts)
        print(json.dumps({"status": "CPU_CHECKED", "n": len(rows), "domains": COUNTS,
                          "max_prompt_tokens": max(row["prompt_tokens"] for row in rows), "gpu_loaded": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
