#!/usr/bin/env python3
"""Train an 8B Qwen3 student with TRL 0.24 GRPO and frozen cache rewards.

Fork of the sealed G6 short-thinking GRM producer (4f555eb8730614e9d0...).
FSDP1 shards the actor and frozen reference. Sampling, reward lookup, epoch
ordering, optimization budget, and loss use the original G6 protocol.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import importlib.metadata
import inspect
import itertools
import json
import math
import os
from pathlib import Path
import random
import re
import sys
from typing import Any


CHOICES = ("A", "B", "C", "D")
SCHEMA = "wmg_qwen3_8b_fsdp1_grpo_v1"
TRAINING_VERSIONS = {"torch": "2.8.0", "trl": "0.24.0", "transformers": "4.57.3",
                     "accelerate": "1.11.0", "vllm": "0.11.0"}
DECIDER_ADAPTER_SHA = {
    "decider_sft_expected_rating": "74e66777775fc1b3c811a7564dc46b6481170b6c3075392576d78d5e473051be",
    "decider_expected_rating": "94cad9a662e6dd5225d3cde8d85d32f3e25a0bb4e28e464be6538681a9d59014",
}
DECIDER_EXPECTED_KIND = {
    "decider_sft_expected_rating": "frozen_sft4375_native_rating",
    "decider_expected_rating": "frozen_joint_rl4_native_rating",
}
ROW_KEYS = {
    "sample_id", "prompt", "messages", "reward_by_choice", "teacher_identity",
    "cache_sha256", "cache_record_sha256", "domain", "input_sha256",
}


def require(ok: Any, message: str) -> None:
    if not ok:
        raise ValueError(message)


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_sha(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        require(key not in result, "Duplicate JSON key")
        result[key] = value
    return result


def parse_json(text: str) -> Any:
    return json.loads(text, object_pairs_hook=no_duplicate_keys)


def parse_selection(completion: Any) -> str | None:
    """Parse a final structured answer, never an isolated reasoning letter."""
    if isinstance(completion, list):
        if not completion or not isinstance(completion[-1], dict):
            return None
        completion = completion[-1].get("content")
    if not isinstance(completion, str):
        return None
    text = completion.strip()
    # Qwen chat templates can prefill <think>, so a completion may only contain
    # its closing tag.  Only the text after the final closing tag is an answer.
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1].strip()
    elif "<think>" in text:
        return None
    if re.search(r"</?answer\b", text, flags=re.I):
        matches = list(re.finditer(r"<answer>\s*(.*?)\s*</answer>", text, re.S | re.I))
        if not matches or text[matches[-1].end():].strip():
            return None
        final = matches[-1].group(1).strip()
    else:
        fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.S | re.I)
        final = fenced.group(1).strip() if fenced else text
        # Allow a terminal JSON object following prose, but not arbitrary
        # letter extraction or a JSON example followed by more reasoning.
        candidates = [final[i:] for i, c in enumerate(final) if c == "{"]
        final = next((c for c in reversed(candidates) if _json_choice(c)), "")
    return _json_choice(final)


def _json_choice(text: str) -> str | None:
    try:
        value = parse_json(text)
    except (ValueError, TypeError):
        return None
    if not isinstance(value, dict) or not isinstance(value.get("selection"), str):
        return None
    choice = value["selection"].strip()
    return choice if choice in CHOICES else None


def epoch_order(n: int, batch: int, seed: int, epoch: int) -> list[int]:
    require(n > 0 and batch > 0, "Empty data or invalid rollout batch")
    order = list(range(n))
    random.Random(seed + epoch).shuffle(order)
    missing = (-n) % batch
    if missing:
        order += list(itertools.islice(itertools.cycle(order), missing))
    return order


class EpochPaddedRepeatSampler:
    """TRL RepeatSampler semantics, with deterministic complete padded epochs.

    steps_per_generation is a number of *microsteps* in TRL, not optimizer
    updates. Repeated loader inputs preserve TRL's generation-buffer contract.
    """
    def __init__(self, n: int, batch: int, generations: int, repeats: int, seed: int):
        self.n, self.batch, self.generations = n, batch, generations
        self.repeats, self.seed, self.epoch = repeats, seed, 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        indices = epoch_order(self.n, self.batch, self.seed, self.epoch)
        for start in range(0, len(indices), self.batch):
            chunk = indices[start:start + self.batch]
            for _ in range(self.repeats):
                for index in chunk:
                    yield from itertools.repeat(index, self.generations)

    def __len__(self) -> int:
        return math.ceil(self.n / self.batch) * self.batch * self.generations * self.repeats


def training_plan(cfg: dict, n: int) -> dict:
    p, u, g = (cfg[k] for k in ("rollout_prompt_batch_size", "update_prompt_batch_size", "num_generations"))
    world, micro = cfg["world_size"], cfg["per_device_train_batch_size"]
    require(p % u == 0, "Rollout prompt batch must divide into whole update batches")
    require((u * g) % (world * micro) == 0, "Invalid optimizer batch/microbatch mapping")
    require((p * g) % (world * micro) == 0, "Invalid generation batch/microbatch mapping")
    require(p % world == 0, "Each rank must receive a whole number of reward groups")
    per_epoch = math.ceil(n / p)
    updates = p // u
    return {
        "unique_train_rows": n, "rollouts_per_epoch": per_epoch,
        "padded_prompt_presentations_per_epoch": per_epoch * p,
        "padding_duplicates_per_epoch": per_epoch * p - n,
        "total_padding_duplicates": (per_epoch * p - n) * cfg["num_train_epochs"],
        "generation_batch_size_completions": p * g,
        "optimizer_batch_size_completions": u * g,
        "gradient_accumulation_microsteps": u * g // (world * micro),
        "steps_per_generation_microsteps": p * g // (world * micro),
        "optimizer_updates_per_rollout": updates,
        "total_rollouts": per_epoch * cfg["num_train_epochs"],
        "total_optimizer_steps": per_epoch * cfg["num_train_epochs"] * updates,
        "primary_rollout_endpoint": cfg["primary_rollout_endpoint"],
        "primary_optimizer_endpoint": cfg["primary_rollout_endpoint"] * updates,
        "epoch_optimizer_endpoints": [per_epoch * updates * e for e in range(1, cfg["num_train_epochs"] + 1)],
        "epoch_order_sha256": [digest(epoch_order(n, p, cfg["seed"], e)) for e in range(cfg["num_train_epochs"])],
    }


def read_config(path: str) -> dict:
    cfg = parse_json(Path(path).read_text())
    require(cfg.get("schema") == SCHEMA, "Unknown engine config schema")
    require(cfg.get("run_type") in ("production", "smoke"), "Set run_type explicitly")
    for key in ("model_path", "model_identity", "output_dir", "train_files", "teacher_identity", "reward_cache_sha256"):
        require(cfg.get(key), f"Missing concrete config field: {key}")
    fixed = {"num_generations": 6, "beta": .001, "learning_rate": 1e-6,
             "loss_type": "grpo", "num_iterations": 1, "scale_rewards": "group",
             "importance_sampling_level": "token", "lr_scheduler_type": "constant",
             "sync_ref_model": False, "vllm_importance_sampling_correction": False,
             "full_parameter_training": True, "vllm_enable_sleep_mode": False,
             "enable_thinking": True, "rollout_temperature": 1.0, "top_p": 1.0,
             "top_k": None, "epsilon": .2, "optim": "adamw_torch", "weight_decay": 0.0,
             "max_grad_norm": 1.0, "seed": 42, "per_device_train_batch_size": 1,
             "max_prompt_length": 8192, "max_completion_length": 512}
    if cfg["run_type"] == "production":
        fixed.update(rollout_prompt_batch_size=512, update_prompt_batch_size=128,
                     num_train_epochs=2, primary_rollout_endpoint=110, expected_unique_train_rows=48019)
    for key, value in fixed.items():
        require(cfg.get(key) == value, f"Fixed protocol field changed: {key} expected {value!r}")
    world = cfg.get("world_size")
    tp = cfg.get("vllm_tensor_parallel_size")
    require(type(world) is int and world in (4, 8), "Use a supported four- or eight-rank FSDP1 topology")
    require(type(tp) is int and tp in (2, 4) and world % tp == 0, "Use vLLM TP 2 or 4 dividing world size")
    gpu_ids = cfg.get("cuda_visible_devices", "").split(",")
    require(len(gpu_ids) == len(set(gpu_ids)) == world and all(gpu.isdecimal() for gpu in gpu_ids),
            "Specify one distinct physical GPU index per FSDP rank")
    utilization = cfg.get("vllm_gpu_memory_utilization")
    require(type(utilization) in (int, float) and 0 < utilization < 1, "Pin a valid per-GPU rollout memory fraction")
    require(type(cfg.get("max_num_batched_tokens")) is int and cfg["max_num_batched_tokens"] >= 8704,
            "Rollout scheduling must allow the complete prompt plus completion")
    require(type(cfg.get("vllm_max_num_seqs")) is int and cfg["vllm_max_num_seqs"] >= 1,
            "Pin a positive vLLM concurrency limit")
    kind = cfg.get("teacher_kind")
    teacher = cfg["teacher_identity"]
    require(isinstance(teacher, dict), "Teacher identity must be structured")
    if kind in DECIDER_ADAPTER_SHA:
        require(teacher.get("adapter_sha256") == DECIDER_ADAPTER_SHA[kind]
                and teacher.get("kind") == DECIDER_EXPECTED_KIND[kind]
                and teacher.get("reward_transform") == "expected_rating"
                and teacher.get("rating_values") == [1, 2, 3, 4, 5]
                and teacher.get("temperature") == teacher.get("inference_temperature") == 1.0,
                "Expected-rating cache differs from the registered frozen Decider teacher")
    else:
        require(kind == "grm_score" and teacher.get("kind") == "official_deepseek_grm_27b_group4"
                and teacher.get("repo") == "BBQGOD/DeepSeek-GRM-27B"
                and teacher.get("revision") == "896978bf3f7bf4f818e6cb0981664a4ad1dc4b14"
                and teacher.get("raw_score_scale") == [1, 10], "Unknown GRM teacher identity")
    require(re.fullmatch(r"[0-9a-f]{64}", cfg["reward_cache_sha256"]), "Pin original reward-cache SHA")
    require(not cfg.get("peft_config"), "LoRA/PEFT not part of this run")
    return cfg


def iter_rows(path: Path):
    if path.suffix == ".jsonl":
        with path.open() as f:
            for line in f:
                if line.strip():
                    yield parse_json(line)
    elif path.suffix == ".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
            yield from batch.to_pylist()
    else:
        raise ValueError("Use pinned .jsonl or .parquet training files")


def load_rows(cfg: dict) -> tuple[list[dict], list[dict]]:
    rows, pins, seen = [], [], set()
    for entry in cfg["train_files"]:
        path = Path(entry["path"]).resolve()
        require(file_sha(path) == entry["sha256"], f"Training file SHA mismatch: {path}")
        count = 0
        for row in iter_rows(path):
            require(isinstance(row, dict) and not (set(row) - ROW_KEYS),
                    "Unknown training columns; GT/labels and score-only evidence are forbidden")
            sid = row.get("sample_id")
            require(isinstance(sid, str) and sid and sid not in seen, "Missing/duplicate sample_id")
            seen.add(sid)
            messages = row.get("prompt", row.get("messages"))
            require(isinstance(messages, list) and messages and messages[-1].get("role") == "user",
                    "Training prompt must be messages ending in user; no teacher/GT answer")
            for message in messages:
                require(set(message) == {"role", "content"} and message["role"] in ("system", "user")
                        and isinstance(message["content"], str), "Invalid actor prompt message")
            reward = row.get("reward_by_choice")
            require(isinstance(reward, dict) and set(reward) == set(CHOICES), "Four reward choices required")
            maximum = 5 if cfg["teacher_kind"] in DECIDER_ADAPTER_SHA else 10
            require(all(type(v) in (int, float) and math.isfinite(v) and 1 <= v <= maximum
                        for v in reward.values()), "Reward outside frozen teacher scale")
            require(row.get("teacher_identity") == cfg["teacher_identity"], "Row teacher identity mismatch")
            require(row.get("cache_sha256") == cfg["reward_cache_sha256"], "Row cache provenance mismatch")
            rows.append({"sample_id": sid, "messages": messages, "reward_by_choice": reward,
                         "domain": row.get("domain", "unknown")})
            count += 1
        require(count == entry["rows"], f"Training row count mismatch: {path}")
        pins.append({"path": str(path), "sha256": entry["sha256"], "rows": count})
    require(len(rows) == cfg["expected_unique_train_rows"], "Unexpected unique training size")
    return rows, pins


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def append_json(path: Path, value: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")


def verify_model_identity(cfg: dict) -> dict:
    """Independently verify source bytes, including every pinned weight shard."""
    root = Path(cfg["model_path"]).resolve()
    identity = cfg["model_identity"]
    require(isinstance(identity, dict) and Path(identity["path"]).resolve() == root,
            "Student identity path differs from initialization")
    pins = identity.get("files_sha256")
    require(isinstance(pins, dict) and pins and
            {"config.json", "tokenizer.json", "tokenizer_config.json"}.issubset(pins),
            "Pin model configuration and tokenizer source files")
    weight_files = sorted(k for k in pins if k.endswith(".safetensors"))
    require(weight_files and not any("adapter" in k for k in weight_files),
            "Pin full initialization weights, not an adapter-only identity")
    model_cfg = parse_json((root / "config.json").read_text())
    require(model_cfg.get("model_type") == "qwen3" and model_cfg.get("hidden_size") == 4096
            and model_cfg.get("num_hidden_layers") == 36, "Expected the full Qwen3-8B architecture")
    if (root / "model.safetensors.index.json").is_file():
        require("model.safetensors.index.json" in pins, "Unpinned model weight index")
        index = parse_json((root / "model.safetensors.index.json").read_text())
        require(set(index["weight_map"].values()).issubset(pins), "Unpinned indexed weight shard")
    verified = {}
    for name, expected in sorted(pins.items()):
        path = (root / name).resolve()
        require(path.is_relative_to(root) and re.fullmatch(r"[0-9a-f]{64}", expected),
                "Invalid initialization file pin")
        actual = file_sha(path)
        require(actual == expected, f"Initialization bytes changed: {name}")
        verified[name] = actual
    return {"path": str(root), "identity_sha256": digest(identity),
            "verified_files_sha256": verified, "verified_full_weight_shards": weight_files,
            "verification": "independent per-rank full-file SHA256 before model loading"}


def checkpoint_payload_pins(path: Path, resumable: bool) -> dict:
    files = sorted(p for p in path.rglob("*") if p.is_file() and
                   p.name != "protocol_endpoint.json" and not p.name.endswith(".tmp"))
    require(files, "Empty checkpoint payload")
    require(all(p.resolve().is_relative_to(path.resolve()) for p in files),
            "Checkpoint payload points outside its directory")
    names = {str(p.relative_to(path)) for p in files}
    require("trainer_state.json" in names, "Checkpoint lacks trainer state")
    if resumable:
        require({"pytorch_model_fsdp.bin", "optimizer.bin", "scheduler.pt"}.issubset(names),
                "Checkpoint lacks resumable FSDP1 full-state model or optimizer files")
    index_path = path / "model.safetensors.index.json"
    if index_path.is_file():
        shards = set(parse_json(index_path.read_text())["weight_map"].values())
        require(shards and shards.issubset(names), "Checkpoint lacks a complete HF weight export")
    else:
        require("model.safetensors" in names, "Checkpoint lacks a full HF weight export")
    return {str(p.relative_to(path)): file_sha(p) for p in files}


def shutdown_runtime(trainer, torch, output: Path) -> dict:
    """Orderly successful-path shutdown; process exit is still controller-owned."""
    import gc
    rank = int(os.environ["RANK"])
    actions = []
    try:
        trainer.accelerator.wait_for_everyone()
        actions.append("accelerator_barrier")
        torch.cuda.synchronize()
        actions.append("cuda_synchronize")
        llm = trainer.llm
        engine = llm.llm_engine
        client = engine.engine_core
        require(callable(getattr(client, "shutdown", None)), "No reviewed public vLLM shutdown interface")
        client.shutdown()
        actions.append("vllm_EngineCoreClient_shutdown")
        del trainer.llm
        del client, engine, llm
        gc.collect()
        torch.cuda.empty_cache()
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
        actions.append("post_vllm_barrier")
        from vllm.distributed.parallel_state import destroy_model_parallel, destroy_distributed_environment
        destroy_model_parallel()
        actions.append("vllm_destroy_model_parallel")
        destroy_distributed_environment()
        actions.append("vllm_destroy_distributed_environment")
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        actions.append("torch_default_process_group_destroyed")
        result = {"schema": "wmg_runtime_cleanup_v1", "status": "CALLS_RETURNED",
                  "rank": rank, "actions": actions, "process_exit_verified": False}
        atomic_json(output / f"cleanup_rank_{rank}.json", result)
        return result
    except Exception as error:
        atomic_json(output / f"cleanup_rank_{rank}.json", {
            "schema": "wmg_runtime_cleanup_v1", "status": "FAIL", "rank": rank,
            "actions": actions, "error": repr(error), "process_exit_verified": False})
        raise


class CachedReward:
    __name__ = "frozen_world_model_cache"

    def __init__(self, rows: list[dict], group_size: int):
        self.by_id = {row["sample_id"]: row["reward_by_choice"] for row in rows}
        self.group_size = group_size
        self.last_stats = None

    def __call__(self, completions, sample_id, reward_by_choice, **kwargs):
        require(len(completions) == len(sample_id) == len(reward_by_choice), "Cache/completion alignment lost")
        require(len(completions) % self.group_size == 0, "Partial GRPO groups")
        rewards, choices, groups = [], [], 0
        for text, sid, cached in zip(completions, sample_id, reward_by_choice):
            require(sid in self.by_id and cached == self.by_id[sid], "Mutated/misaligned frozen cache")
            choice = parse_selection(text)
            choices.append(choice)
            rewards.append(float(cached[choice]) if choice else 0.0)
        distinct = 0
        for start in range(0, len(sample_id), self.group_size):
            require(len(set(sample_id[start:start + self.group_size])) == 1, "GRPO group mixes different histories")
            groups += 1
            distinct += len(set(c for c in choices[start:start + self.group_size] if c))
        self.last_stats = [len(choices), sum(c is None for c in choices), groups, distinct,
                           *[choices.count(c) for c in CHOICES]]
        return rewards


def run_train(cfg: dict, rows: list[dict], pins: list[dict], plan: dict,
              config_path: str, resume: str | None) -> None:
    output = Path(cfg["output_dir"])
    resume_step = plan["primary_optimizer_endpoint"]
    require(not (output / "COMPLETE.json").exists(), "Completed run cannot be overwritten")
    if (output / "run_binding.json").exists():
        require(resume, "An existing initialized run requires explicit --resume-from")
    if resume:
        path = Path(resume).resolve()
        require(path == (output / f"checkpoint-{resume_step}").resolve(), "Wrong resume checkpoint for this run")
        receipt = parse_json((path / "protocol_endpoint.json").read_text())
        require(receipt.get("resume_eligible") is True and
                receipt.get("files_sha256") == checkpoint_payload_pins(path, resumable=True),
                "Resume checkpoint or its recorded files changed")
    model_verification = verify_model_identity(cfg)
    # All heavyweight/GPU-capable imports are confined to the explicit train command.
    import torch
    from transformers import AutoTokenizer, TrainerCallback, set_seed
    from trl import GRPOConfig, GRPOTrainer
    import trl.trainer.grpo_trainer as trl_engine
    from torch.distributed.fsdp import FullyShardedDataParallel, ShardingStrategy
    from unittest.mock import patch

    world = str(cfg["world_size"])
    tp_size = cfg["vllm_tensor_parallel_size"]
    require(os.environ.get("WORLD_SIZE") == os.environ.get("LOCAL_WORLD_SIZE") == world,
            f"Launch on one node with {world} torchrun ranks")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == cfg["cuda_visible_devices"], "Wrong physical actor GPUs")
    versions = {p: importlib.metadata.version(p).split("+", 1)[0] for p in TRAINING_VERSIONS}
    require(versions == TRAINING_VERSIONS, f"Unexpected 8B trainer stack: {versions}")
    os.environ["FSDP_VERSION"] = "1"
    os.environ["FSDP_STATE_DICT_TYPE"] = "FULL_STATE_DICT"
    require(Path(cfg["model_path"]).is_dir(), "Use a pinned local model snapshot")
    set_seed(cfg["seed"])
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_path"], local_files_only=True,
                                             padding_side="left", truncation_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    lengths, rendered_hashes, prepared = [], [], []
    for row in rows:
        text = tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=True,
                                             enable_thinking=cfg["enable_thinking"])
        length = len(tokenizer(text, add_special_tokens=False)["input_ids"])
        require(length <= cfg["max_prompt_length"], f"Prompt would truncate: {row['sample_id']} length={length}")
        lengths.append(length)
        rendered_hashes.append(hashlib.sha256(text.encode()).hexdigest())
        prepared.append({"prompt": text, "sample_id": row["sample_id"],
                         "reward_by_choice": row["reward_by_choice"], "domain": row["domain"]})

    class RowsDataset(torch.utils.data.Dataset):
        def __len__(self): return len(prepared)
        def __getitem__(self, index): return prepared[index]

    reward_fn = CachedReward(rows, cfg["num_generations"])

    class AuditedGRPOTrainer(GRPOTrainer):
        def _get_train_sampler(self, dataset=None):
            return EpochPaddedRepeatSampler(len(self.train_dataset if dataset is None else dataset),
                cfg["rollout_prompt_batch_size"], self.num_generations,
                self.num_iterations * self.args.steps_per_generation, cfg["seed"])

        def _save_optimizer_and_scheduler(self, output_dir):
            # All declared endpoints export HF weights for evaluation. Only
            # the common comparison checkpoint also saves the full FSDP state.
            if self.state.global_step == resume_step:
                super()._save_optimizer_and_scheduler(output_dir)

        def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
            values = super()._calculate_rewards(inputs, prompts, completions, completion_ids_list)
            thinking_counts = [len(completions), 0, 0]
            for index, completion in enumerate(completions):
                text = completion[-1].get("content", "") if isinstance(completion, list) else completion
                text = text if isinstance(text, str) else ""
                closed = "</think>" in text
                thought = text.split("</think>", 1)[0].removeprefix("<think>").strip() if closed else ""
                genuine = text.lstrip().startswith("<think>") and closed and bool(thought)
                thinking_counts[1] += int(closed)
                thinking_counts[2] += int(genuine)
                if cfg["run_type"] == "smoke":
                    append_json(output / f"runtime_completions_rank_{os.environ['RANK']}.jsonl", {
                        "sample_id": inputs[index].get("sample_id") if index < len(inputs) else None,
                        "raw_completion": text, "completion_tokens": len(completion_ids_list[index]),
                        "parsed_choice": parse_selection(completion), "thinking_closed": closed,
                        "actual_nonempty_closed_thinking": genuine})
            thinking_stats = self.accelerator.gather(torch.tensor(thinking_counts, dtype=torch.float64,
                device=self.accelerator.device)).reshape(-1, 3).sum(0)
            thinking_mode = "train" if self.model.training else "eval"
            self._metrics[thinking_mode]["thinking/closed_fraction"].append(
                thinking_stats[1].item() / thinking_stats[0].item())
            self._metrics[thinking_mode]["thinking/actual_nonempty_closed_fraction"].append(
                thinking_stats[2].item() / thinking_stats[0].item())
            stats = self.accelerator.gather(torch.tensor(reward_fn.last_stats, dtype=torch.float64,
                                                        device=self.accelerator.device)).reshape(-1, 8).sum(0)
            n = stats[0].item()
            mode = "train" if self.model.training else "eval"
            self._metrics[mode]["format/invalid_fraction"].append(stats[1].item() / n)
            self._metrics[mode]["format/valid_fraction"].append(1 - stats[1].item() / n)
            self._metrics[mode]["sampling/unique_valid_choices_per_group"].append(stats[3].item() / stats[2].item())
            for i, choice in enumerate(CHOICES):
                self._metrics[mode][f"selection/{choice}_fraction"].append(stats[4 + i].item() / n)
            return values

    code_pin = file_sha(__file__)
    source_pins = {"trl_grpo_trainer": file_sha(inspect.getfile(GRPOTrainer)),
                   "trl_grpo_config": file_sha(inspect.getfile(GRPOConfig))}
    binding = {"schema": "wmg_grpo_run_binding_v1", "config_sha256": file_sha(config_path),
               "engine_sha256": code_pin, "source_sha256": source_pins, "training_files": pins,
               "teacher_identity": cfg["teacher_identity"], "reward_cache_sha256": cfg["reward_cache_sha256"],
               "student_identity": cfg["model_identity"],
               "student_identity_verification": model_verification,
               "sample_ids_sha256": digest([r["sample_id"] for r in rows]),
               "rendered_prompts_sha256": digest(rendered_hashes), "prompt_tokens": {
                   "min": min(lengths), "max": max(lengths), "sum": sum(lengths)}, "plan": plan,
               "versions": {p: importlib.metadata.version(p) for p in TRAINING_VERSIONS},
               "vllm_rank_seeds": {str(rank): cfg["seed"] + rank // tp_size for rank in range(cfg["world_size"])},
               "distribution": {"backend": "fsdp1_full_shard", "actor_and_reference_sharded": True,
                                "wrap_class": "Qwen3DecoderLayer", "reduce_each_microbatch": True,
                                "state_dict_type": "FULL_STATE_DICT", "rollout_tp_size": tp_size,
                                "mixed_precision_optimizer_state": "fp32"},
               "resume_optimizer_step": resume_step,
               "objective": "standard TRL GRPO: clipped token ratio, group-normalized sampled advantage, fixed-reference KL; no CE/CRL/SchemeB/TIS",
               "full_parameter_training": True, "reference": "same pinned initialization, independently loaded, frozen; no sync",
               "implementation_choices_not_reported_in_paper": {k: cfg[k] for k in (
                   "seed", "rollout_temperature", "top_p", "top_k", "epsilon", "enable_thinking",
                   "lr_scheduler_type", "max_grad_norm", "optim", "weight_decay", "per_device_train_batch_size")}}

    class AuditCallback(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            if state.is_world_process_zero:
                output.mkdir(parents=True, exist_ok=True)
                path = output / "run_binding.json"
                if path.exists(): require(parse_json(path.read_text()) == binding, "Resume run binding changed")
                else: atomic_json(path, binding)
                atomic_json(output / "resolved_config.json", cfg)
            return control

        def on_step_end(self, args, state, control, **kwargs):
            endpoints = set(plan["epoch_optimizer_endpoints"] + [plan["primary_optimizer_endpoint"]])
            if state.global_step in endpoints: control.should_save = True
            return control

        def on_log(self, args, state, control, logs=None, **kwargs):
            if state.is_world_process_zero and logs is not None:
                record = dict(logs, optimizer_step=state.global_step,
                              rollout_equivalent=state.global_step / plan["optimizer_updates_per_rollout"],
                              complete_rollouts=state.global_step // plan["optimizer_updates_per_rollout"])
                append_json(output / "training_metrics.jsonl", record)
            return control

        def on_save(self, args, state, control, **kwargs):
            # All ranks must finish checkpoint/RNG writes before rank zero hashes
            # the complete payload, and none may advance into the next rollout.
            trainer.accelerator.wait_for_everyone()
            if state.is_world_process_zero:
                path = output / f"checkpoint-{state.global_step}"
                resumable = state.global_step == resume_step
                payload = checkpoint_payload_pins(path, resumable=resumable)
                atomic_json(path / "protocol_endpoint.json", {
                    "schema": "wmg_grpo_checkpoint_endpoint_v1", "binding_sha256": digest(binding),
                    "optimizer_step": state.global_step,
                    "rollout_step": state.global_step // plan["optimizer_updates_per_rollout"],
                    "primary_110_rollout_endpoint": state.global_step == plan["primary_optimizer_endpoint"],
                    "epoch_endpoint": state.global_step in plan["epoch_optimizer_endpoints"],
                    "resume_eligible": resumable,
                    "files_sha256": payload,
                    "payload_bytes": sum((path / name).stat().st_size for name in payload),
                    "process_exit_verified": False,
                    "selection_basis": "prespecified training budget, never test metrics"})
                print(f"SEALED_CHECKPOINT {path}", flush=True)
            trainer.accelerator.wait_for_everyone()
            return control

    args = GRPOConfig(
        output_dir=str(output), num_train_epochs=cfg["num_train_epochs"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=plan["gradient_accumulation_microsteps"],
        generation_batch_size=plan["generation_batch_size_completions"],
        num_generations=cfg["num_generations"], num_iterations=1,
        max_prompt_length=cfg["max_prompt_length"], max_completion_length=cfg["max_completion_length"],
        learning_rate=cfg["learning_rate"], lr_scheduler_type="constant", warmup_steps=0,
        beta=.001, scale_rewards="group", loss_type="grpo", importance_sampling_level="token",
        epsilon=cfg["epsilon"], epsilon_high=cfg["epsilon"], delta=None,
        sync_ref_model=False, vllm_importance_sampling_correction=False,
        temperature=cfg["rollout_temperature"], top_p=cfg["top_p"], top_k=cfg["top_k"],
        use_vllm=True, vllm_mode="colocate", vllm_tensor_parallel_size=tp_size,
        vllm_gpu_memory_utilization=cfg["vllm_gpu_memory_utilization"],
        vllm_enable_sleep_mode=cfg["vllm_enable_sleep_mode"],
        use_liger_loss=False, mask_truncated_completions=False, top_entropy_quantile=1.0,
        bf16=True, fp16=False, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        fsdp="full_shard auto_wrap",
        fsdp_config={"transformer_layer_cls_to_wrap": ["Qwen3DecoderLayer"],
                     "use_orig_params": True, "sync_module_states": True,
                     "cpu_ram_efficient_loading": False},
        model_init_kwargs={"dtype": "bfloat16", "attn_implementation": cfg["attn_implementation"],
                           "local_files_only": True, "use_cache": False},
        optim=cfg["optim"], max_grad_norm=cfg["max_grad_norm"], weight_decay=cfg["weight_decay"],
        seed=cfg["seed"], data_seed=cfg["seed"], remove_unused_columns=False,
        shuffle_dataset=False, disable_dropout=True, dataloader_num_workers=0,
        dataloader_drop_last=False, eval_strategy="no", save_strategy="no",
        logging_strategy="steps", logging_steps=1, report_to="none",
        save_safetensors=True, save_only_model=False, ddp_find_unused_parameters=False,
        log_completions=False,
    )
    require(args.steps_per_generation == plan["steps_per_generation_microsteps"], "TRL generation units changed")
    real_llm = trl_engine.LLM

    def resource_pinned_llm(*args_, **kwargs):
        # TRL 0.24 hardcodes 4096 here. This local constructor override only
        # changes the token scheduling budget; installed packages stay untouched.
        kwargs["max_num_batched_tokens"] = cfg["max_num_batched_tokens"]
        kwargs["max_num_seqs"] = cfg["vllm_max_num_seqs"]
        # Each TP group generates its shared batch with the same random stream.
        kwargs["seed"] = cfg["seed"] + int(os.environ["RANK"]) // tp_size
        return real_llm(*args_, **kwargs)

    with patch.object(trl_engine, "LLM", resource_pinned_llm):
        trainer = AuditedGRPOTrainer(model=cfg["model_path"], reward_funcs=reward_fn, args=args,
                                     train_dataset=RowsDataset(), processing_class=tokenizer,
                                     callbacks=[AuditCallback()])
    plugin = trainer.accelerator.state.fsdp_plugin
    require(trainer.is_fsdp_enabled and plugin.fsdp_version == 1 and plugin.use_orig_params
            and plugin.sharding_strategy == ShardingStrategy.FULL_SHARD,
            "Actual trainer did not enable the registered FSDP1 FULL_SHARD resources")
    require(isinstance(trainer.ref_model, FullyShardedDataParallel), "Reference was not sharded")
    # evaluation_mode/no_grad is not identical to requires_grad=False. Make the
    # fixed reference contract explicit, without changing TRL's loss function.
    trainer.ref_model.requires_grad_(False)
    require(not any(p.requires_grad for p in trainer.ref_model.parameters()), "Reference must be frozen")
    require(all(p.requires_grad for p in trainer.model.parameters()), "Actor is not full-parameter trainable")
    require(not ({p.data_ptr() for p in trainer.ref_model.parameters() if p.numel()} &
                 {p.data_ptr() for p in trainer.model.parameters() if p.numel()}), "Reference aliases actor weights")
    # Trainer calls no_sync directly. FSDP1 would then retain unsharded
    # gradients for all 192 microsteps at world size four. Reduce each batch
    # while preserving Trainer's boundaries and loss scaling for optimizer steps.
    with patch.object(trainer.accelerator, "no_sync", new=lambda model: nullcontext()):
        trainer.train(resume_from_checkpoint=resume)
    require(trainer.state.global_step == plan["total_optimizer_steps"], "Incomplete training budget")
    require(file_sha(__file__) == code_pin, "Engine changed during training")
    is_main = trainer.is_world_process_zero()
    final_optimizer_step = trainer.state.global_step
    shutdown_runtime(trainer, torch, output)
    if is_main:
        endpoints = sorted(set(plan["epoch_optimizer_endpoints"] + [plan["primary_optimizer_endpoint"]]))
        for step in endpoints:
            require((output / f"checkpoint-{step}" / "protocol_endpoint.json").is_file(), "Missing endpoint seal")
        atomic_json(output / "COMPLETE.json", {"schema": "wmg_grpo_training_artifacts_v2", "status": "ARTIFACTS_COMPLETE_EXIT_PENDING",
            "process_exit_verified": False, "requires_controller_exit0": True,
            "binding_sha256": digest(binding), "final_optimizer_step": final_optimizer_step,
            "final_rollout_step": plan["total_rollouts"], "prespecified_optimizer_endpoints": endpoints,
            "resume_optimizer_step": resume_step,
            "checkpoint_seals_sha256": {str(step): file_sha(output / f"checkpoint-{step}" / "protocol_endpoint.json") for step in endpoints},
            "cleanup_rank_files_expected": [f"cleanup_rank_{rank}.json" for rank in range(cfg["world_size"])],
            "test_used_for_training_or_selection": False})


def self_test() -> None:
    positive = {'<answer>{"selection":"A"}</answer>': 'A',
                'I considered A. </think> <answer>{"selection":"D"}</answer>': 'D',
                '{"selection":"B"}': 'B', '```json\n{"selection":"C"}\n```': 'C'}
    negative = ['A', 'I like A more than B.', '<think>{"selection":"A"}',
                '<think>{"selection":"A"}</think>', '{"selection":"A","selection":"B"}',
                '<answer>{"selection":"A"}</answer> actually B', '{"selection":"E"}',
                '<answer>{"selection":"A"}</answer><answer>{"selection":"D"}', '{"selection":["A"]}']
    for text, choice in positive.items(): require(parse_selection(text) == choice, "Positive parser probe failed")
    for text in negative: require(parse_selection(text) is None, "Reasoning/invalid answer accepted")
    order = epoch_order(5, 4, 42, 0)
    require(len(order) == 8 and set(order[:5]) == set(range(5)) and order[5:] == order[:3], "Epoch padding lost rows")
    require(epoch_order(5, 4, 42, 1) != order, "Epoch shuffle does not change")
    sampler = EpochPaddedRepeatSampler(5, 4, 6, 2, 42)
    values = list(sampler)
    require(len(values) == len(sampler) == 96, "Sampler length mismatch")
    require(all(len(set(values[i:i+6])) == 1 for i in range(0, len(values), 6)), "Broken GRPO groups")
    rows = [{"sample_id": "x", "reward_by_choice": dict(zip(CHOICES, [1, 2, 3, 4.5]))}]
    reward = CachedReward(rows, 6)
    texts = ['{"selection":"D"}'] * 5 + ['Reasoning mentions A, but no final answer']
    require(reward(texts, ['x'] * 6, [rows[0]['reward_by_choice']] * 6) == [4.5] * 5 + [0.], "Cache reward mismatch")
    # Confirm label rejection independently of the byte checksum, so merely
    # resealing a label-bearing file cannot bypass the actor-data contract.
    import tempfile
    with tempfile.TemporaryDirectory(prefix="wmg_grpo_cpu_contract_") as work:
        path = Path(work) / "train.jsonl"
        teacher = {"kind": "unit_test_fixture"}
        row = {"sample_id": "fixture", "prompt": [{"role": "user", "content": "Choose an item."}],
               "reward_by_choice": dict(zip(CHOICES, [1, 2, 3, 5])),
               "teacher_identity": teacher, "cache_sha256": "0" * 64}
        cache_cfg = {"train_files": [], "expected_unique_train_rows": 1, "teacher_kind": "decider_sft_expected_rating",
                     "teacher_identity": teacher, "reward_cache_sha256": "0" * 64}
        def seal_fixture():
            path.write_text(json.dumps(row) + "\n")
            cache_cfg["train_files"] = [{"path": str(path), "sha256": file_sha(path), "rows": 1}]
        seal_fixture()
        require(len(load_rows(cache_cfg)[0]) == 1, "Valid frozen training cache rejected")
        row["label"] = "D"
        seal_fixture()
        try:
            load_rows(cache_cfg)
        except ValueError:
            pass
        else:
            raise AssertionError("GT-bearing training row was accepted")
        model = Path(work) / "model_fixture"
        model.mkdir()
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
            (model / name).write_text("{}")
        (model / "config.json").write_text(json.dumps({"model_type": "qwen3", "hidden_size": 4096,
                                                       "num_hidden_layers": 36}))
        weight = model / "model.safetensors"
        weight.write_bytes(b"synthetic byte-check fixture; not tensor weights")
        model_cfg = {"model_path": str(model), "model_identity": {"path": str(model),
            "files_sha256": {p.name: file_sha(p) for p in model.iterdir()}}}
        require(len(verify_model_identity(model_cfg)["verified_full_weight_shards"]) == 1,
                "Valid initialization byte pins rejected")
        weight.write_bytes(b"changed fixture")
        try:
            verify_model_identity(model_cfg)
        except ValueError:
            pass
        else:
            raise AssertionError("Changed initialization bytes accepted")
        checkpoint = Path(work) / "checkpoint_fixture"
        checkpoint.mkdir()
        for name in ("model.safetensors", "trainer_state.json"):
            (checkpoint / name).write_bytes(b"synthetic seal fixture")
        require(len(checkpoint_payload_pins(checkpoint, resumable=False)) == 2, "HF endpoint seal incomplete")
        for name in ("pytorch_model_fsdp.bin", "optimizer.bin", "scheduler.pt"):
            (checkpoint / name).write_bytes(b"synthetic resume fixture")
        require(len(checkpoint_payload_pins(checkpoint, resumable=True)) == 5, "Resumable endpoint seal incomplete")
    plan = training_plan(dict(rollout_prompt_batch_size=512, update_prompt_batch_size=128,
        num_generations=6, world_size=4, per_device_train_batch_size=1,
        num_train_epochs=2, primary_rollout_endpoint=110, seed=42), 48019)
    for key, value in dict(rollouts_per_epoch=94, padding_duplicates_per_epoch=109,
        total_padding_duplicates=218, primary_optimizer_endpoint=440, total_optimizer_steps=752,
        steps_per_generation_microsteps=768, gradient_accumulation_microsteps=192).items():
        require(plan[key] == value, f"Counter mapping failed: {key}")
    print(json.dumps({"status": "PASS", "parser_probes": len(positive) + len(negative),
                      "sampler_and_cache_checks": "PASS", "label_resealed_attack": "REJECTED",
                      "initialization_byte_tamper": "REJECTED", "checkpoint_payload_seal": "PASS",
                      "production_plan": plan}, indent=2))


def loss_probe() -> None:
    """CPU-only gradient/sign probe of the installed, unmodified TRL loss."""
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Run loss-probe with CUDA_VISIBLE_DEVICES=''")
    from collections import defaultdict
    from types import SimpleNamespace
    import torch
    from trl import GRPOTrainer

    class Probe:
        pass

    probe = Probe()
    probe.model = torch.nn.Linear(1, 1)
    probe.accelerator = SimpleNamespace(gather=lambda x: x, num_processes=1)
    probe.args = SimpleNamespace(delta=None)
    probe.top_entropy_quantile = 1.0
    probe.beta = .001
    probe.importance_sampling_level = "token"
    probe.epsilon_low = probe.epsilon_high = .2
    probe.use_vllm = False
    probe.vllm_importance_sampling_correction = False
    probe.loss_type = "grpo"
    probe.current_gradient_accumulation_steps = 1
    probe._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
    probe._get_per_token_logps_and_entropies = lambda *a, **k: (probe.logps, torch.zeros_like(probe.logps))
    masks = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.float32)
    inputs = {"prompt_ids": torch.zeros(2, 1, dtype=torch.long), "prompt_mask": torch.ones(2, 1),
              "completion_ids": torch.zeros(2, 3, dtype=torch.long), "completion_mask": masks,
              "ref_per_token_logps": torch.zeros(2, 3), "old_per_token_logps": torch.zeros(2, 3),
              "advantages": torch.tensor([1., -1.])}
    probe.logps = torch.zeros(2, 3, requires_grad=True)
    loss = GRPOTrainer._compute_loss(probe, probe.model, inputs)
    loss.backward()
    require(torch.all(probe.logps.grad[0, :2] < 0).item(), "Positive advantage must increase chosen log probability")
    require(torch.all(probe.logps.grad[1] > 0).item(), "Negative advantage must decrease chosen log probability")
    require(probe.logps.grad[0, 2].item() == 0, "Padding receives gradient")
    inputs["advantages"] = torch.zeros(2)
    probe.logps = torch.full((2, 3), -math.log(2), requires_grad=True)
    kl_loss = GRPOTrainer._compute_loss(probe, probe.model, inputs)
    require(abs(kl_loss.item() - .001 * (1 - math.log(2))) < 1e-7, "KL sign/estimator mismatch")
    kl_loss.backward()
    require(torch.all(probe.logps.grad[masks.bool()] < 0).item(), "KL does not pull current toward reference")
    print(json.dumps({"status": "PASS", "device": "cpu", "loss_type": "grpo",
                      "installed_loss_sha256": file_sha(inspect.getfile(GRPOTrainer)),
                      "signed_advantage_and_padding_gradient": "PASS", "reference_kl_value_and_gradient": "PASS"}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "train", "self-test", "loss-probe"])
    parser.add_argument("--config")
    parser.add_argument("--resume-from")
    cli = parser.parse_args()
    if cli.command == "self-test":
        self_test(); return
    if cli.command == "loss-probe":
        loss_probe(); return
    require(cli.config, "--config is required")
    cfg = read_config(cli.config)
    rows, pins = load_rows(cfg)
    plan = training_plan(cfg, len(rows))
    require(plan["primary_rollout_endpoint"] <= plan["total_rollouts"], "Primary endpoint lies after final budget")
    if cli.command == "check":
        print(json.dumps({"status": "READY_CPU_CONTRACT", "config_sha256": file_sha(cli.config),
                          "training_files": pins, "plan": plan,
                          "gpu_smoke_verified": False}, indent=2)); return
    run_train(cfg, rows, pins, plan, cli.config, cli.resume_from)


if __name__ == "__main__":
    main()
