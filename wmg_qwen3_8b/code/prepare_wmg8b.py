#!/usr/bin/env python3
"""Verify and map the archived WMG assets onto a new server."""

import argparse
from collections import Counter
from contextlib import ExitStack
from itertools import islice, zip_longest
import json
from pathlib import Path

from train_qwen3_8b import (
    SCHEMA, atomic_json, file_sha, parse_json, read_config, require, training_plan,
    verify_model_identity,
)


PROTOCOL = Path(__file__).with_name("wmg8b_protocol.json")
ARMS = {"grm": "grm_score", "rl4": "decider_expected_rating",
        "sft4375": "decider_sft_expected_rating"}
SFT_SEAL = "wmg_frozen_sft4375_expected_rating_cache_v1"
TRAIN_ROWS = 48_019


def model_config(model, protocol):
    return {"model_path": str(model), "model_identity": dict(protocol["model_identity"], path=str(model))}


def arm_assets(root, protocol, name):
    folder = root / "data/train/actors" / name
    actor = folder / "actor_inputs.jsonl"
    if name == "sft4375":
        seal = parse_json((folder / "COMPLETE.json").read_text())
        require(seal.get("schema") == SFT_SEAL and seal.get("status") == "PASS"
                and seal.get("n_queries") == TRAIN_ROWS and seal.get("n_candidate_rewards") == TRAIN_ROWS * 4
                and seal.get("production_result_eligible") is True, "Complete, merged SFT reward seal required")
        hashes = seal["files_sha256"]
        actor_sha, reward_sha = hashes[actor.name], hashes["reward_cache.jsonl"]
        require(file_sha(folder / "reward_cache.jsonl") == reward_sha == seal["cache_sha256"], "SFT reward cache differs")
    else:
        pin = protocol["arm_assets"][name]
        actor_sha, reward_sha = pin["actor_sha256"], pin["reward_cache_sha256"]
    require(file_sha(actor) == actor_sha, f"Sealed actor bytes differ: {actor}")
    with actor.open() as stream:
        first = parse_json(next(stream))
    require(first["cache_sha256"] == reward_sha, f"Reward cache identity differs: {actor}")
    return {"teacher_kind": ARMS[name], "teacher_identity": first["teacher_identity"], "reward_cache_sha256": reward_sha,
            "train_files": [{"path": str(actor), "rows": TRAIN_ROWS, "sha256": actor_sha}]}


def compare_actor_rows(arms, protocol):
    counts, uids = Counter(), set()
    identity_fields = ("sample_id", "domain", "input_sha256", "prompt")
    with ExitStack() as stack:
        streams = [stack.enter_context(Path(arm["train_files"][0]["path"]).open()) for arm in arms.values()]
        for lines in zip_longest(*streams):
            require(all(lines), "Actor lengths differ")
            anchor, *other = map(parse_json, lines)
            uid = anchor["sample_id"]
            require(uid not in uids and all(all(row[k] == anchor[k] for k in identity_fields) for row in other),
                    f"Actor UID, domain, prompt, input digest or order differs: {uid}")
            uids.add(uid)
            counts[anchor["domain"]] += 1
    require(dict(counts) == protocol["verified_shared_prompt_domain_counts"], "Train domains or counts differ")


def write_config(path, cfg):
    if path.exists():
        require(parse_json(path.read_text()) == cfg, f"This config already has a different identity: {path}")
    else:
        atomic_json(path, cfg)
    return read_config(str(path))


def prepare(root, model, output, gpus, tp, mem, allow_pending_sft, smoke):
    protocol = parse_json(PROTOCOL.read_text())
    model_args = model_config(model, protocol)
    verify_model_identity(model_args)
    available = {name: arm_assets(root, protocol, name) for name in ("grm", "rl4")}
    if (root / "data/train/actors/sft4375/COMPLETE.json").is_file():
        available["sft4375"] = arm_assets(root, protocol, "sft4375")
    else:
        require(allow_pending_sft or smoke, "SFT4375 rewards must be finished and merged first")
    compare_actor_rows(available, protocol)
    gpu_ids = gpus.split(",")
    require(len(gpu_ids) in (4, 8) and len(set(gpu_ids)) == len(gpu_ids) and all(g.isdecimal() for g in gpu_ids),
            "Use four or eight distinct physical device IDs")
    require(tp in (2, 4) and len(gpu_ids) % tp == 0 and 0 < mem < 1, "Invalid shared layout")
    shared = dict(protocol["shared_training_settings"], **model_args, schema=SCHEMA, run_type="production",
                  world_size=len(gpu_ids), cuda_visible_devices=gpus,
                  vllm_tensor_parallel_size=tp, vllm_gpu_memory_utilization=mem)
    if smoke:
        # A real reward/optimizer/checkpoint smoke with one short rollout. It never produces a production endpoint.
        selected = dict(available["rl4"])
        target = output / "smoke" / "actor_inputs.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        with Path(selected["train_files"][0]["path"]).open("rb") as stream:
            content = b"".join(islice(stream, 32))
        if target.exists():
            require(target.read_bytes() == content, "Smoke input identity differs")
        else:
            target.write_bytes(content)
        selected["train_files"] = [{"path": str(target), "sha256": file_sha(target), "rows": 32}]
        cfg = dict(shared, **selected, output_dir=str(target.parent / "train"))
        cfg.update(run_type="smoke", expected_unique_train_rows=32, num_train_epochs=1,
                   rollout_prompt_batch_size=32, update_prompt_batch_size=16, primary_rollout_endpoint=1)
        path = target.parent / "config.json"
        cfg = write_config(path, cfg)
        return {"smoke": str(path), "plan": training_plan(cfg, 32)}
    configs = {}
    for arm, assets in available.items():
        path = output / arm / "config.json"
        cfg = write_config(path, dict(shared, **assets, output_dir=str(path.parent / "train")))
        plan = training_plan(cfg, TRAIN_ROWS)
        require(plan["total_optimizer_steps"] == 752 and plan["primary_optimizer_endpoint"] == 440,
                "Matched production schedule differs")
        configs[arm] = str(path)
    return {"production": configs, "sft_ready": "sft4375" in available, "plan": plan}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--gpus", required=True)
    p.add_argument("--tp", type=int, default=4, help="vLLM rollout tensor-parallel size")
    p.add_argument("--vllm-mem", type=float, default=.22, help="Shared vLLM memory fraction across arms")
    p.add_argument("--allow-pending-sft", action="store_true", help="Prepare only sealed GRM and RL4 configs")
    p.add_argument("--smoke", action="store_true", help="Write a one-rollout 32-prompt diagnostic config")
    a = p.parse_args()
    info = prepare(a.assets.resolve(), a.model.resolve(), a.output.resolve(), a.gpus, a.tp, a.vllm_mem,
                   a.allow_pending_sft, a.smoke)
    print(json.dumps({"status": "CPU_CONFIGURED", "gpu_smoke_verified": False, **info}, indent=2))


if __name__ == "__main__":
    main()
