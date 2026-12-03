#!/usr/bin/env python3
"""Read-only CPU audit of an explicitly authorized 2-to-4-rank continuation.

This never rewrites a checkpoint, initializes CUDA, loads a model, or launches
training. The optional --out writes only a separate audit JSON.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from decider_usersim.runtime import (
    RESUME_FIELDS, epoch_order, global_batches, lr_factor,
    question_loss_weight, validate_progress,
)

# These are execution/provenance metadata, not learning settings. Changed
# optional entry flags must be cleared so ordinary --resume does not re-baseline.
ALLOWED_CONFIG_CHANGES = {
    "world_size", "CUDA_VISIBLE_DEVICES", "out", "resume", "migrate_from", "zero_shot_from",
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(value):
    """Independent typed hash including tensor dtype, shape, and exact bytes."""
    h = hashlib.sha256()

    def add(v):
        if isinstance(v, dict):
            h.update(b"dict")
            for key in sorted(v, key=lambda x: (type(x).__name__, repr(x))):
                add(key); add(v[key])
        elif isinstance(v, (tuple, list)):
            h.update(type(v).__name__.encode()); h.update(str(len(v)).encode())
            for item in v:
                add(item)
        elif torch.is_tensor(v):
            h.update(b"tensor"); h.update(str(v.dtype).encode()); h.update(str(tuple(v.shape)).encode())
            h.update(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(v, np.ndarray):
            h.update(b"ndarray"); h.update(str(v.dtype).encode()); h.update(str(v.shape).encode())
            h.update(v.tobytes())
        else:
            h.update(type(v).__name__.encode()); h.update(repr(v).encode()); h.update(b"\0")

    add(value)
    return h.hexdigest()


def equal_tree(a, b, name="state"):
    if type(a) is not type(b):
        raise ValueError(f"Type mismatch at {name}: {type(a)} / {type(b)}")
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError(f"Keys differ at {name}")
        for key in a:
            equal_tree(a[key], b[key], f"{name}.{key}")
    elif isinstance(a, (tuple, list)):
        if len(a) != len(b):
            raise ValueError(f"Length differs at {name}")
        for i, (x, y) in enumerate(zip(a, b)):
            equal_tree(x, y, f"{name}[{i}]")
    elif torch.is_tensor(a):
        if a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a, b):
            raise ValueError(f"Tensor differs at {name}")
    elif isinstance(a, np.ndarray):
        if a.dtype != b.dtype or not np.array_equal(a, b):
            raise ValueError(f"Array differs at {name}")
    elif a != b:
        raise ValueError(f"Value differs at {name}: {a!r} / {b!r}")


def loss_scaling_audit():
    """Simulate DDP averaging and compare actual mixed-class CE gradients."""
    generator = torch.Generator().manual_seed(314159)
    checked = []
    for n in (1, 3, 8, 16, 32):
        original = torch.randn(n, 6, generator=generator, dtype=torch.float64)
        nopts = torch.tensor([2, 6, 4] * math.ceil(n / 3))[:n]
        gold = torch.arange(n) % nopts
        mask = torch.arange(6)[None, :] >= nopts[:, None]
        reference = original.clone().requires_grad_()
        reference_loss = F.cross_entropy(reference.masked_fill(mask, float("-inf")), gold)
        reference_loss.backward()
        for world in (2, 4):
            for micro in (1, 3, 8, 13):
                logits = original.clone().requires_grad_()
                weighted = logits.sum() * 0
                coverage = []
                for rank in range(world):
                    local = list(range(rank, n, world)); coverage.extend(local)
                    for start in range(0, len(local), micro):
                        ids = local[start:start + micro]
                        ce = F.cross_entropy(logits[ids].masked_fill(mask[ids], float("-inf")), gold[ids])
                        # The trainer applies the weight before backward; DDP
                        # subsequently averages rank parameter gradients.
                        weighted = weighted + ce * question_loss_weight(len(ids), n, world) / world
                    if not local and question_loss_weight(0, n, world) != 0:
                        raise ValueError("Empty-rank dummy loss has nonzero weight")
                weighted.backward()
                if (sorted(coverage) != list(range(n))
                        or not torch.allclose(weighted, reference_loss, atol=1e-12, rtol=0)
                        or not torch.allclose(logits.grad, reference.grad, atol=1e-12, rtol=0)):
                    raise ValueError(f"DDP CE normalization differs: n={n}, world={world}, micro={micro}")
                checked.append({"global_questions": n, "world": world, "micro_rows": micro})
    return {"status": "PASS", "cases": len(checked), "global_question_counts": [1, 3, 8, 16, 32],
            "rank_counts": [2, 4], "micro_rows": [1, 3, 8, 13],
            "loss_and_gradient_match_tolerance": 1e-12, "includes_empty_rank_and_real_epoch_tail_16": True}


def audit(source, target):
    source, target = Path(source).resolve(), Path(target).resolve()
    if source == target:
        raise ValueError("Migration must use a distinct checkpoint")
    for checkpoint in (source, target):
        if not (checkpoint / "COMPLETE").is_file():
            raise ValueError(f"Missing COMPLETE: {checkpoint}")
    oldcfg = json.loads((source / "run_config.json").read_text())
    newcfg = json.loads((target / "run_config.json").read_text())
    if oldcfg.get("baseline_only") or newcfg.get("baseline_only"):
        raise ValueError("A baseline-only adapter is not resumable")
    if oldcfg["world_size"] != 2 or newcfg["world_size"] != 4:
        raise ValueError("This audit requires the authorized 2-to-4-rank migration")
    if newcfg["CUDA_VISIBLE_DEVICES"] != "0,5,6,7" or oldcfg["CUDA_VISIBLE_DEVICES"] != "0,7":
        raise ValueError("Physical device mapping differs from the user-authorized allocation")
    if oldcfg.keys() != newcfg.keys():
        raise ValueError("Config schema changed; explicit independent review is required")
    changes = {k: {"old": oldcfg[k], "new": newcfg[k]} for k in oldcfg if oldcfg[k] != newcfg[k]}
    illegal = set(changes) - ALLOWED_CONFIG_CHANGES
    if illegal:
        raise ValueError(f"Unauthorized learning/config changes: {sorted(illegal)}")
    if newcfg.get("migrate_from") or newcfg.get("zero_shot_from"):
        raise ValueError("Offline migration must clear special migration/baseline entry flags")
    newrun = Path(newcfg["out"]).resolve()
    if target.parent.parent != newrun or newrun == Path(oldcfg["out"]).resolve():
        raise ValueError("Target checkpoint is not isolated in its new run")
    rootcfg = json.loads((newrun / "run_config.json").read_text())
    for field in RESUME_FIELDS:
        if rootcfg[field] != newcfg[field]:
            raise ValueError(f"New run/checkpoint resume config differs: {field}")
    latest = Path((newrun / "latest_checkpoint.txt").read_text().strip()).resolve()
    if latest != target:
        raise ValueError("New run latest pointer does not identify the migrated checkpoint")
    old = torch.load(source / "trainer_state.pt", map_location="cpu", weights_only=False)
    new = torch.load(target / "trainer_state.pt", map_location="cpu", weights_only=False)
    equal_tree(old["config"], oldcfg, "source.config")
    equal_tree(new["config"], newcfg, "target.config")
    states = {}
    for key in ("optimizer", "scheduler", "progress"):
        equal_tree(old[key], new[key], key)
        states[key] = fingerprint(old[key])
        if fingerprint(new[key]) != states[key]:
            raise ValueError(f"Independent hash mismatch: {key}")
    for checkpoint, state in ((source, old), (target, new)):
        progress = json.loads((checkpoint / "progress.json").read_text())
        equal_tree(progress, state["progress"], "progress_json")
        for file in ("trainer_state.pt", "progress.json"):
            if not (checkpoint / file).resolve().is_relative_to(checkpoint):
                raise ValueError(f"Checkpoint state link escapes its own directory: {checkpoint / file}")
    progress = new["progress"]
    validate_progress(progress, newcfg["n_train"], newcfg["global_batch"], newcfg["epochs"])
    if progress.get("migration_baseline_pending") or new["scheduler"]["last_epoch"] != progress["update"]:
        raise ValueError("Migration would rebaseline or resume an inconsistent LR step")
    if newcfg["global_batch"] != 32 or newcfg["n_train"] != 110000 or newcfg["epochs"] != 4:
        raise ValueError("Authorized data/batch/epoch identity changed")
    if newcfg["total_updates"] != 13752 or newcfg["updates_per_epoch"] != 3438:
        raise ValueError("Training length changed")
    step_values = {int(value["step"].item()) for value in new["optimizer"]["state"].values()}
    if step_values != {progress["update"]}:
        raise ValueError(f"Adam per-parameter step mismatch: {step_values}")
    expected_lr = newcfg["lr"] * lr_factor(progress["update"], newcfg["warmup"], newcfg["total_updates"])
    for group in new["optimizer"]["param_groups"]:
        if not math.isclose(group["lr"], expected_lr, rel_tol=1e-12, abs_tol=1e-15):
            raise ValueError("Saved Adam LR differs from unchanged scheduler progression")
    files = {}
    for src in sorted(source.iterdir()):
        if src.is_file() and src.name not in {"COMPLETE", "run_config.json", "trainer_state.pt", "progress.json"}:
            dst = target / src.name
            if not dst.is_file() or digest(src) != digest(dst):
                raise ValueError(f"Adapter/tokenizer/Decider payload changed: {src.name}")
            files[src.name] = digest(src)
    if not {"adapter_model.safetensors", "adapter_config.json", "decider_config.json"}.issubset(files):
        raise ValueError("Essential adapter payload missing")
    for relative, expected in newcfg["source_sha256"].items():
        if digest(ROOT / relative) != expected:
            raise ValueError(f"Frozen training code changed: {relative}")
    for directory_key, sha_key in (("data", "data_sha256"), ("validation_data", "validation_sha256")):
        directory = Path(newcfg[directory_key])
        if not (directory / "COMPLETE").is_file() or digest(directory / "manifest.json") != newcfg[sha_key]:
            raise ValueError(f"Current data/cache identity changed: {directory_key}")
    upstream = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT / "vendor/decider", text=True).strip()
    if upstream != newcfg["upstream_revision"]:
        raise ValueError("Upstream Decider revision changed")
    oldrng, newrng = old["rng_by_rank"], new["rng_by_rank"]
    if len(oldrng) != 2 or len(newrng) != 4:
        raise ValueError("Missing source or target rank RNG")
    expected_keys = set(oldrng[0])
    rng_report, cuda_hashes = [], []
    for rank, state in enumerate(newrng):
        if set(state) != expected_keys:
            raise ValueError(f"Rank RNG fields changed: {rank}")
        for key in ("torch", "cuda"):
            a, b = state[key], oldrng[0][key]
            if not torch.is_tensor(a) or a.dtype != b.dtype or a.shape != b.shape:
                raise ValueError(f"Rank {rank} has invalid {key} generator state schema")
        cuda_hashes.append(fingerprint(state["cuda"]))
        inherited = [i for i, oldstate in enumerate(oldrng) if fingerprint(oldstate) == fingerprint(state)]
        rng_report.append({"new_rank": rank, "physical_device": newcfg["CUDA_VISIBLE_DEVICES"].split(",")[rank],
                           "state_sha256": fingerprint(state), "cuda_sha256": cuda_hashes[-1],
                           "identical_source_ranks": inherited})
    if len(set(cuda_hashes)) != 4:
        raise ValueError("Rank CUDA RNG streams are duplicated")
    # Epoch permutations are generated independently of rank RNG. Check all
    # epochs, the exact resume suffix, and the real 16-question final update.
    coverage = []
    for epoch in range(newcfg["epochs"]):
        order = epoch_order(newcfg["n_train"], newcfg["seed"], epoch)
        if sorted(order) != list(range(newcfg["n_train"])):
            raise ValueError("Epoch order is not a unique complete permutation")
        batches = list(global_batches(order, 32))
        for _, batch in batches:
            for world in (2, 4):
                ranks = [batch[r::world] for r in range(world)]
                restored = [ranks[i % world][i // world] for i in range(len(batch))]
                if restored != batch:
                    raise ValueError("Rank striding changed global batch membership")
        start = progress["next_batch"] if epoch == progress["epoch"] else 0
        if epoch >= progress["epoch"]:
            remaining = [i for _, batch in global_batches(order, 32, start) for i in batch]
            if remaining != order[start * 32:]:
                raise ValueError("Resume would repeat or skip training examples")
        coverage.append({"epoch": epoch, "questions": len(order), "updates": len(batches),
                         "tail_global_questions": len(batches[-1][1]),
                         "order_sha256": hashlib.sha256(np.asarray(order, dtype="<u4").tobytes()).hexdigest()})
    return {"status": "PASS", "source_checkpoint": str(source), "target_checkpoint": str(target),
            "progress": progress, "allowed_configuration_changes": changes,
            "identical_state_fingerprints": states, "identical_payload_sha256": files,
            "optimizer_parameter_states": len(new["optimizer"]["state"]), "next_update_lr": expected_lr,
            "rng_by_new_rank": rng_report, "epoch_global_coverage": coverage,
            "loss_scaling": loss_scaling_audit(),
            "required_runtime_followup": [
                "Launch ordinary --resume using four ranks with physical mapping 0,5,6,7.",
                "Confirm resume update/cursor, first new train update, actual_questions=32 and four-rank parameter gradients.",
                "New-rank RNG derivation must be recorded by migration provenance; structural equality checks alone do not prove the derivation.",
                "Dropout assignment, padding and floating-point reduction order change; bitwise continuation is not promised.",
                "Preserve original evaluation files and completion events with original provenance for historical reports."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source")
    parser.add_argument("--target")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if not args.self_test and (not args.source or not args.target):
        parser.error("Provide --source and --target, or --self-test")
    result = loss_scaling_audit() if args.self_test else audit(args.source, args.target)
    result["generated_at"] = datetime.now().astimezone().isoformat()
    if args.out:
        output = args.out.resolve()
        if any(output.is_relative_to(Path(p).resolve()) for p in (args.source, args.target) if p):
            parser.error("Audit output must not be inside either checkpoint")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
