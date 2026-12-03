#!/usr/bin/env python3
"""Offline, audited 2-to-4-rank continuation; never change the trainer or source run.

This preserves the global batch, sample cursor, optimizer, scheduler and adapter.
DDP partitioning and dropout streams change, so future bitwise identity is not
promised. CUDA is used only in a short child restricted to the requested idle
GPU, to construct new RNG streams through the public torch.Generator API.
"""

import argparse
import copy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from decider_usersim.runtime import (
    RESUME_FIELDS, atomic_json, sha256_file, state_fingerprint,
    validate_progress, validate_resume_config,
)


def fail_unless(condition, message):
    if not condition:
        raise ValueError(message)


def local_path(value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def verify_source(source):
    run = source.parent.parent
    required = ("COMPLETE", "adapter_model.safetensors", "adapter_config.json",
                "trainer_state.pt", "progress.json", "run_config.json")
    for name in required:
        fail_unless((source / name).is_file(), f"Missing source checkpoint file: {name}")
    stop = json.loads((run / "STOPPED.json").read_text())
    fail_unless(Path(stop["checkpoint"]).resolve() == source, "STOPPED points to a different checkpoint")
    fail_unless(Path((run / "latest_checkpoint.txt").read_text().strip()).resolve() == source,
                "Source is not the stopped run's latest checkpoint")
    old = json.loads((source / "run_config.json").read_text())
    run_config = json.loads((run / "run_config.json").read_text())
    saved = torch.load(source / "trainer_state.pt", map_location="cpu", weights_only=False)
    fail_unless(saved["config"] == old, "Checkpoint state/config metadata differ")
    validate_resume_config(run_config, old)
    progress = json.loads((source / "progress.json").read_text())
    fail_unless(saved["progress"] == progress == stop["progress"], "STOPPED/state/progress disagree")
    fail_unless(old["world_size"] == 2 and old["CUDA_VISIBLE_DEVICES"] == "0,7",
                "Only the authorized physical 0,7 two-rank source is supported")
    fail_unless(old.get("smoke") is False and not old.get("baseline_only"),
                "Source must be a production training checkpoint")
    fail_unless(old["global_batch"] == 32 and old["epochs"] == 4 and old["n_train"] == 110000,
                "Expected the authorized batch-32, 110000-question, four-epoch experiment")
    fail_unless(old.get("adaptation") == "lora_only" and old.get("all_parameters_trainable") is False,
                "Full-parameter checkpoints are not supported")
    fail_unless(not progress.get("migration_baseline_pending"), "A pending baseline cannot be migrated")
    validate_progress(progress, old["n_train"], old["global_batch"], old["epochs"])
    fail_unless(progress["epoch"] < old["epochs"], "Training has already completed")
    fail_unless(saved["scheduler"]["last_epoch"] == progress["update"], "Scheduler/cursor disagreement")
    fail_unless(len(saved["rng_by_rank"]) == 2, "Source must contain both rank RNG states")
    for rank_rng in saved["rng_by_rank"]:
        fail_unless(set(rank_rng) == {"python", "numpy", "torch", "cuda"}, "Unexpected RNG schema")
        fail_unless(torch.is_tensor(rank_rng["cuda"]), "A source CUDA RNG state is missing")
    source_hashes = {}
    for relative, expected in old["source_sha256"].items():
        actual = sha256_file(ROOT / relative)
        fail_unless(actual == expected, f"Protected trainer source changed: {relative}")
        source_hashes[relative] = actual
    for field, sha_key, manifest_key in (("data", "data_sha256", "data_manifest"),
                                          ("validation_data", "validation_sha256", "validation_manifest")):
        directory = local_path(old[field])
        fail_unless((directory / "COMPLETE").is_file(), f"Incomplete cache: {directory}")
        fail_unless(sha256_file(directory / "manifest.json") == old[sha_key], "Cache manifest changed")
        fail_unless(json.loads((directory / "manifest.json").read_text()) == old[manifest_key],
                    "Embedded cache manifest differs")
    identity = old["model_identity"]
    model = Path(identity["path"])
    fail_unless(local_path(old["model"]) == model and (model / "COMPLETE").exists(), "Model identity changed")
    fail_unless(sha256_file(model / "config.json") == identity["config_sha256"], "Base model config changed")
    for name in ("decider_config.json", "model.safetensors.index.json", "model_lock.json"):
        key = name + "_sha256"
        if key in identity:
            fail_unless(sha256_file(model / name) == identity[key], f"Model identity changed: {name}")
    if "model_lock_sha256" in identity:
        fail_unless(sha256_file(ROOT / "configs" / "decider_model_lock.json") == identity["model_lock_sha256"],
                    "Project model lock changed")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT / "vendor" / "decider", text=True).strip()
    fail_unless(revision == old["upstream_revision"], "Decider upstream revision changed")
    return run, old, saved, source_hashes


def new_rank_rng(seed, cuda_state):
    return {"python": random.Random(seed).getstate(),
            "numpy": np.random.RandomState(seed).get_state(),
            "torch": torch.Generator(device="cpu").manual_seed(seed).get_state(),
            "cuda": cuda_state}


def make_cuda_rng(seeds, physical_device):
    # Only the isolated child touches CUDA; the parent loads all training state on CPU.
    code = """import json,sys,torch
seeds=json.loads(sys.argv[1])
assert torch.cuda.device_count()==1
states=[torch.Generator(device='cuda:0').manual_seed(seed).get_state() for seed in seeds]
torch.save(states,sys.argv[2])
"""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(physical_device))
    with tempfile.TemporaryDirectory(prefix="decider-rng-") as temporary:
        output = Path(temporary) / "rng.pt"
        subprocess.run([sys.executable, "-c", code, json.dumps(seeds), str(output)],
                       env=env, check=True, timeout=120)
        return torch.load(output, map_location="cpu", weights_only=True)


def migrate(source, output, rng_device=5):
    source, output = Path(source).resolve(), Path(output).resolve()
    fail_unless(not output.exists(), f"Destination must not already exist: {output}")
    fail_unless(rng_device in (5, 6), "New CUDA streams may only be initialized on physical GPU 5 or 6")
    run, old, saved, source_code_hashes = verify_source(source)
    protected_source = {name: sha256_file(source / name) for name in
                        ("adapter_model.safetensors", "adapter_config.json", "trainer_state.pt",
                         "progress.json", "run_config.json", "COMPLETE")}
    stop_sha = sha256_file(run / "STOPPED.json")
    optimizer_fp = state_fingerprint(saved["optimizer"])
    scheduler_fp = state_fingerprint(saved["scheduler"])
    progress_fp = state_fingerprint(saved["progress"])
    new = copy.deepcopy(old)
    new.update(world_size=4, CUDA_VISIBLE_DEVICES="0,5,6,7", out=str(output), resume="latest", migrate_from=None)
    changed = {key: {"old": old.get(key), "new": new.get(key)} for key in old.keys() | new.keys()
               if old.get(key) != new.get(key)}
    fail_unless(set(changed) <= {"world_size", "CUDA_VISIBLE_DEVICES", "out", "resume", "migrate_from"},
                "Unexpected configuration change")
    fail_unless(all(old[key] == new[key] for key in RESUME_FIELDS if key != "world_size"),
                "A protected training setting changed")
    # Fixed hash-derived seeds avoid reusing the old rank-1 seed for the new rank 1.
    seeds = [int.from_bytes(hashlib.sha256(
        f"decider-world-size-v1:{old['seed']}:{saved['progress']['update']}:{rank}".encode()
    ).digest()[:4], "little") for rank in (1, 2)]
    cuda_states = make_cuda_rng(seeds, rng_device)
    old_rng = saved["rng_by_rank"]
    new_rng = [old_rng[0], new_rank_rng(seeds[0], cuda_states[0]),
               new_rank_rng(seeds[1], cuda_states[1]), old_rng[1]]
    fail_unless(len({state_fingerprint(item["cuda"]) for item in new_rng}) == 4,
                "CUDA RNG streams are not distinct")
    changed_state = dict(saved, config=new, rng_by_rank=new_rng)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + f".preparing.{os.getpid()}")
    fail_unless(not staging.exists(), f"Staging directory already exists: {staging}")
    staging.mkdir()
    checkpoint = staging / "checkpoints" / source.name
    checkpoint.mkdir(parents=True)
    excluded = {"COMPLETE", "run_config.json", "trainer_state.pt", "progress.json",
                "training_state", "training_state_versions"}
    try:
        for entry in source.iterdir():
            if entry.name in excluded:
                continue
            fail_unless(entry.is_file() and not entry.is_symlink(), f"Unexpected static checkpoint entry: {entry}")
            shutil.copy2(entry, checkpoint / entry.name)
            fail_unless(sha256_file(entry) == sha256_file(checkpoint / entry.name), f"Copy mismatch: {entry}")
        revision = checkpoint / "training_state_versions" / "state_world_size_migration"
        revision.mkdir(parents=True)
        torch.save(changed_state, revision / "trainer_state.pt")
        atomic_json(revision / "progress.json", saved["progress"])
        (checkpoint / "training_state").symlink_to(revision.relative_to(checkpoint), target_is_directory=True)
        for name in ("trainer_state.pt", "progress.json"):
            (checkpoint / name).symlink_to(Path("training_state") / name)
        atomic_json(checkpoint / "run_config.json", new)
        atomic_json(staging / "run_config.json", new)
        reloaded = torch.load(checkpoint / "trainer_state.pt", map_location="cpu", weights_only=False)
        for name, expected in (("optimizer", optimizer_fp), ("scheduler", scheduler_fp), ("progress", progress_fp)):
            fail_unless(state_fingerprint(reloaded[name]) == expected, f"Migration changed {name}")
        validate_resume_config(reloaded["config"], new)
        fail_unless(state_fingerprint(reloaded["rng_by_rank"][0]) == state_fingerprint(old_rng[0]), "Old rank 0 RNG changed")
        fail_unless(state_fingerprint(reloaded["rng_by_rank"][3]) == state_fingerprint(old_rng[1]), "Old rank 1 RNG changed")
        for relative in source_code_hashes:
            dest = staging / "provenance" / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, dest)
        # Retain the pre-migration best model without copying or mutating its data.
        best_file = run / "best_checkpoint.txt"
        best = None
        if saved["progress"].get("best_step") is not None:
            fail_unless(best_file.is_file(), "Source best checkpoint pointer is missing")
            best = Path(best_file.read_text().strip()).resolve()
            fail_unless((best / "COMPLETE").exists(), "Best checkpoint is incomplete")
            best_progress = json.loads((best / "progress.json").read_text())
            fail_unless(best_progress["update"] == saved["progress"]["best_step"], "Best checkpoint pointer mismatch")
            (staging / "best_checkpoint.txt").write_text(str(best) + "\n")
        final_checkpoint = output / "checkpoints" / source.name
        (staging / "latest_checkpoint.txt").write_text(str(final_checkpoint) + "\n")
        proof = {"kind": "explicit_offline_world_size_migration", "created_at": datetime.now().astimezone().isoformat(),
                 "source_checkpoint": str(source), "source_run": str(run), "target_checkpoint": str(final_checkpoint),
                 "source_file_sha256": protected_source, "source_stopped_sha256": stop_sha,
                 "source_code_sha256": source_code_hashes, "script_sha256": sha256_file(__file__),
                 "configuration_changes": changed, "retained_progress": saved["progress"],
                 "optimizer_fingerprint": optimizer_fp, "scheduler_fingerprint": scheduler_fp,
                 "progress_fingerprint": progress_fp, "adapter_sha256": sha256_file(checkpoint / "adapter_model.safetensors"),
                 "target_trainer_state_sha256": sha256_file(checkpoint / "trainer_state.pt"),
                 "rng_mapping": {"0": {"source_rank": 0, "physical_device": 0},
                                 "1": {"source_rank": None, "physical_device": 5, "seed": seeds[0]},
                                 "2": {"source_rank": None, "physical_device": 6, "seed": seeds[1]},
                                 "3": {"source_rank": 1, "physical_device": 7}},
                 "rng_fingerprints": [state_fingerprint(item) for item in new_rng],
                 "previous_best_checkpoint": str(best) if best else None,
                 "global_batch_preserved": True, "sample_order_and_cursor_preserved": True,
                 "optimizer_scheduler_adapter_preserved": True, "baseline_evaluation_restarted": False,
                 "numerical_reproducibility": "New rank partitioning, dropout streams and reduction order change; future bitwise equivalence is not promised",
                 "history_files": "Training/evaluation log history is copied separately; source run remains immutable",
                 "status": "PASS"}
        atomic_json(checkpoint / "migration.json", proof)
        atomic_json(staging / "migration.json", proof)
        for name, expected in protected_source.items():
            fail_unless(sha256_file(source / name) == expected, f"Source changed during migration: {name}")
        fail_unless(sha256_file(run / "STOPPED.json") == stop_sha, "Source STOPPED marker changed during migration")
        fail_unless(Path((run / "latest_checkpoint.txt").read_text().strip()).resolve() == source,
                    "Source latest pointer changed during migration")
        (checkpoint / "COMPLETE").write_text("complete\n")
        os.replace(staging, output)
        print(json.dumps({"status": "PASS", "out": str(output), "checkpoint": str(final_checkpoint),
                          "update": saved["progress"]["update"], "world_size": 4,
                          "physical_devices": "0,5,6,7", "migration": str(output / "migration.json")}, indent=2))
        return proof
    except BaseException:
        # Never leave a COMPLETE-looking destination after failed validation.
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--rng-device", type=int, choices=(5, 6), default=5)
    args = parser.parse_args()
    migrate(args.source_checkpoint, args.out, args.rng_device)


if __name__ == "__main__":
    main()
