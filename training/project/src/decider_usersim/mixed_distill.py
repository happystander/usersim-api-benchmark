"""Guards and numerical primitives for the separate mixed-data experiment.

No existing run is modified. The teacher distribution is over the *ordered valid
options*, not the language-model vocabulary. Soft-phase optimization uses
``0.3 * GT_CE + 0.7 * KL(q_teacher || p_student)`` at T=1. We also report
teacher soft CE separately; it differs from KL by the teacher entropy.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .runtime import atomic_json, sha256_file

STAGE = "kuaisar_movielens_mmlu_soft30_hard70_v1"
PHASES = ("soft", "hard")
EPOCHS = 2


def text_sha256(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def options_sha256(options):
    return text_sha256(json.dumps(options, ensure_ascii=False, separators=(",", ":")))


def input_sha256(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<u4").tobytes()).hexdigest()


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if not line.strip():
                raise ValueError(f"Blank JSONL record {index}: {path}")
            yield json.loads(line)


def validate_rows(rows, *, production=True):
    """Bind labels/options/prompts and verify stratified, disjoint phase IDs."""
    seen = set()
    phases = {name: [] for name in PHASES}
    domains = Counter()
    strata = defaultdict(Counter)
    phase_strata = defaultdict(Counter)
    for index, row in enumerate(rows):
        sid = row.get("sample_id")
        if not isinstance(sid, str) or not sid or sid in seen:
            raise ValueError("Missing or repeated training sample_id")
        seen.add(sid)
        phase, domain, action = row.get("phase"), row.get("domain"), row.get("action")
        if phase not in phases or domain not in ("kuaisar", "movielens", "mmlu") or not action:
            raise ValueError(f"Unknown phase/domain/action: {sid}")
        options = row.get("options")
        label = row.get("correct_index")
        if (not isinstance(options, list) or not 2 <= len(options) <= 255
                or any(not isinstance(x, str) or not x for x in options)
                or type(label) is not int or not 0 <= label < len(options)):
            raise ValueError(f"Invalid ordered options or label: {sid}")
        if (not isinstance(row.get("prompt"), str) or not row["prompt"]
                or row.get("prompt_sha256") != text_sha256(row["prompt"])
                or row.get("options_sha256") != options_sha256(options)):
            raise ValueError(f"Prompt/options hash mismatch: {sid}")
        if len(row.get("student_input_sha256", "")) != 64:
            raise ValueError(f"Missing exact native token hash: {sid}")
        if domain != "mmlu" and (type(row.get("visible_history_count")) is not int
                                  or row["visible_history_count"] < 20):
            raise ValueError(f"Fewer than 20 visible historical interactions: {sid}")
        if domain == "kuaisar" and "search" in action.lower():
            raise ValueError("Search questions are excluded from this recommendation experiment")
        strata[(domain, action, len(options))][label] += 1
        phase_strata[(domain, action, len(options), label)][phase] += 1
        phases[phase].append(index)
        domains[domain] += 1
    if not all(phases.values()):
        raise ValueError("Both disjoint training phases must be nonempty")
    if production:
        if domains["kuaisar"] != 100000 or domains["movielens"] != 100000 or not domains["mmlu"]:
            raise ValueError("Production requires KuaiSAR 100000 + MovieLens 100000 + full MMLU")
        # Integer apportionment may differ by one; reject meaningfully skewed mixtures.
        for key, counts in strata.items():
            values = [counts[k] for k in range(key[2])]
            if max(values) - min(values) > 1:
                raise ValueError(f"Unbalanced answer options in {key}: {values}")
        for key, counts in phase_strata.items():
            if abs(counts["soft"] - .3 * sum(counts.values())) > 1.000001:
                raise ValueError(f"30/70 split is not stratified in {key}")
        if abs(len(phases["soft"]) - .3 * len(seen)) > 1.000001:
            raise ValueError("Soft phase is not 30% of the full mixture")
    return {"phase_indices": phases, "n_rows": len(seen), "domain_counts": dict(domains),
            "phase_counts": {key: len(value) for key, value in phases.items()}}


def validate_native_item(row, item, *, max_length):
    sid = row["sample_id"]
    metadata = item.get("metadata", {})
    expected_ex_id = row.get("cache_ex_id", sid)
    if (item.get("ex_id") != expected_ex_id or item.get("golds") != [row["correct_index"]]
            or item.get("nopts") != [len(row["options"])] or not 0 < len(item["ids"]) <= max_length
            or item.get("slots") != [len(item["ids"]) - 1]):
        raise ValueError(f"Native cache row mismatch: {sid}")
    for key in ("sample_id", "phase", "prompt_sha256", "options_sha256", "student_input_sha256"):
        if metadata.get(key) != row.get(key):
            raise ValueError(f"Native cache metadata mismatch ({key}): {sid}")
    if input_sha256(item["ids"]) != row["student_input_sha256"]:
        raise ValueError(f"Native token sequence changed: {sid}")


def load_teacher(path, manifest_path, rows, rows_path):
    manifest = json.loads(Path(manifest_path).read_text())
    identity = manifest.get("teacher_model", {})
    if (manifest.get("status") != "complete" or manifest.get("temperature") != 1.0
            or not isinstance(identity, dict) or identity.get("status") != "PASS"
            or identity.get("repo") != "Qwen/Qwen3.5-9B"
            or identity.get("revision") != "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
            or manifest.get("protocol", {}).get("enable_thinking") is not False
            or manifest.get("method") != "conditional_option_log_likelihood"
            or manifest.get("probabilities_sha256") != sha256_file(path)
            or manifest.get("rows_sha256") != sha256_file(rows_path)):
        raise ValueError("Teacher manifest is incomplete, unbound or has unsupported probability semantics")
    expected = {row["sample_id"]: row for row in rows if row["phase"] == "soft"}
    result = {}
    for teacher in read_jsonl(path):
        sid = teacher.get("sample_id")
        if sid not in expected or sid in result:
            raise ValueError("Teacher contains unknown, hard-phase or duplicate sample ID")
        row = expected[sid]
        for key in ("prompt_sha256", "options_sha256"):
            if teacher.get(key) != row[key]:
                raise ValueError(f"Teacher alignment mismatch ({key}): {sid}")
        values = np.asarray(teacher.get("probabilities"), dtype=np.float64)
        if (teacher.get("temperature") != 1.0 or values.shape != (len(row["options"]),)
                or not np.isfinite(values).all() or np.any(values < 0)
                or not np.isclose(values.sum(), 1.0, rtol=0, atol=1e-6)):
            raise ValueError(f"Invalid teacher probability vector: {sid}")
        result[sid] = values.tolist()
    if set(result) != set(expected) or manifest.get("n_records") != len(result):
        raise ValueError("Teacher predictions do not cover exactly the soft phase")
    return result, manifest


def masked_log_probabilities(logits, nopts, temperature=1.0):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    if logits.ndim != 2 or nopts.shape != (logits.shape[0],):
        raise ValueError("Incorrect logits/options shape")
    if nopts.dtype not in (torch.int32, torch.int64) or torch.any(nopts < 2) or torch.any(nopts > logits.shape[1]):
        raise ValueError("Invalid option counts")
    mask = torch.arange(logits.shape[1], device=logits.device)[None, :] < nopts[:, None]
    if not torch.isfinite(logits[mask]).all():
        raise ValueError("Valid option logits must be finite")
    # Keep float64 in numerical tests; promote half/bfloat16 for training.
    values = logits if logits.dtype == torch.float64 else logits.float()
    logp = F.log_softmax((values / temperature).masked_fill(~mask, -torch.inf), dim=-1)
    return logp.masked_fill(~mask, 0.0), mask


def soft_option_loss(logits, probabilities, nopts, temperature=1.0):
    """Returns scaled soft CE and KL; teacher input probabilities are always T=1.

    With a nondefault T, q_T=normalize(q**(1/T)) and student logits/T;
    both objectives are multiplied by T**2. Zero probabilities stay exactly zero.
    Masked log-probabilities are zeroed before multiplication, avoiding 0*(-inf).
    """
    logp, mask = masked_log_probabilities(logits, nopts, temperature)
    q = probabilities.to(dtype=logp.dtype, device=logp.device)
    if (q.shape != logits.shape or not torch.isfinite(q).all() or torch.any(q < 0)
            or torch.any(q[~mask] != 0)
            or not torch.allclose(q.sum(-1), torch.ones(q.shape[0], dtype=q.dtype, device=q.device), atol=1e-6, rtol=0)):
        raise ValueError("Teacher mass must be normalized and confined to valid options")
    if temperature != 1.0:
        logq = torch.where(q > 0, q.log() / temperature, -torch.inf)
        q = torch.softmax(logq, -1)
    ce_rows = -(q * logp).sum(-1)
    entropy_rows = -torch.special.xlogy(q, q).sum(-1)
    return ce_rows.mean() * temperature ** 2, (ce_rows - entropy_rows).mean() * temperature ** 2


def hard_option_loss(logits, golds, nopts):
    logp, mask = masked_log_probabilities(logits, nopts)
    if golds.shape != nopts.shape or torch.any(golds < 0) or torch.any(golds >= nopts):
        raise ValueError("Hard target lies outside valid options")
    return -logp.gather(1, golds[:, None]).mean()


def blended_distillation_loss(logits, probabilities, golds, nopts, *, gt_weight=.3, teacher_weight=.7, temperature=1.0):
    if not math.isclose(gt_weight, .3) or not math.isclose(teacher_weight, .7):
        raise ValueError("This experiment requires 0.3 GT CE + 0.7 teacher KL")
    teacher_ce, kl = soft_option_loss(logits, probabilities, nopts, temperature)
    gt_ce = hard_option_loss(logits, golds, nopts)
    return gt_weight * gt_ce + teacher_weight * kl, gt_ce, kl, teacher_ce


def schedule(phase_counts, batch_size):
    if batch_size < 1 or set(phase_counts) != set(PHASES):
        raise ValueError("Invalid mixed-training phase counts")
    result, offset = {}, 0
    for phase in PHASES:
        count = phase_counts[phase]
        updates = math.ceil(count / batch_size)
        if updates < 5:
            raise ValueError("At least five updates per epoch are needed for 0.2-epoch checkpoints")
        within = [math.ceil(updates * fifth / 5) for fifth in range(1, 6)]
        boundaries = [epoch * updates + value for epoch in range(EPOCHS) for value in within]
        result[phase] = {"n": count, "updates_per_epoch": updates, "total_updates": EPOCHS * updates,
                         "global_offset": offset, "checkpoint_phase_updates": boundaries}
        offset += EPOCHS * updates
    return result


def fresh_progress(phase="soft", *, global_update=0, total_questions_seen=0):
    return {"phase": phase, "phase_update": 0, "epoch": 0, "next_batch": 0,
            "phase_questions_seen": 0, "update": global_update,
            "questions_seen": total_questions_seen, "tokens_seen": 0,
            "pending_ood": False, "epoch_endpoint": False}


def validate_progress(progress, plan, batch_size):
    phase = progress.get("phase")
    if phase not in PHASES:
        raise ValueError("Unknown checkpoint phase")
    spec = plan[phase]
    epoch, cursor = progress["epoch"], progress["next_batch"]
    if (type(epoch) is not int or type(cursor) is not int or not 0 <= epoch <= EPOCHS
            or not 0 <= cursor < spec["updates_per_epoch"] or (epoch == EPOCHS and cursor)):
        raise ValueError("Invalid mixed-training checkpoint cursor")
    seen = epoch * spec["n"] + min(cursor * batch_size, spec["n"])
    phase_update = epoch * spec["updates_per_epoch"] + cursor
    prior_seen = 0 if phase == "soft" else EPOCHS * plan["soft"]["n"]
    if (progress["phase_update"] != phase_update or progress["phase_questions_seen"] != seen
            or progress["update"] != spec["global_offset"] + phase_update
            or progress["questions_seen"] != prior_seen + seen):
        raise ValueError("Checkpoint cursor disagrees with exact per-phase membership")
    if progress.get("pending_ood") and phase_update not in spec["checkpoint_phase_updates"]:
        raise ValueError("OOD request outside a scheduled 0.2-epoch checkpoint")


def advance_progress(progress, *, batch_number, count, tokens, plan):
    result = dict(progress)
    spec = plan[result["phase"]]
    at_end = batch_number + 1 == spec["updates_per_epoch"]
    result["phase_update"] += 1
    result["update"] += 1
    result["phase_questions_seen"] += count
    result["questions_seen"] += count
    result["tokens_seen"] += tokens
    result["epoch"] += int(at_end)
    result["next_batch"] = 0 if at_end else batch_number + 1
    result["epoch_endpoint"] = at_end
    result["pending_ood"] = result["phase_update"] in spec["checkpoint_phase_updates"]
    return result


def checkpoint_name(progress):
    return f"step_{progress['update']:08d}"


def save_checkpoint(model, optimizer, scheduler, progress, config, rng_by_rank, directory, base_model):
    """Immutable, atomic, adapter-only checkpoint; BF16 explicitly has no scaler."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    final = directory / checkpoint_name(progress)
    if final.exists():
        validate_checkpoint(final)
        old = json.loads((final / "progress.json").read_text())
        if old != progress or json.loads((final / "run_config.json").read_text()) != config:
            raise ValueError("Refusing to overwrite a checkpoint with different training state")
        return final
    temporary = directory / (final.name + f".tmp.{os.getpid()}")
    temporary.mkdir()
    model.lm.save_pretrained(temporary, safe_serialization=True, save_embedding_layers=False)
    model.tok.save_pretrained(temporary)
    native = json.loads((Path(base_model) / "decider_config.json").read_text())
    native.update(temperature=1.0, temperature_schema_first=1.0, isolated_levels=False,
                  adapted=True, adaptation=STAGE, base_model_local=str(Path(base_model).resolve()),
                  base_model_identity=config["model_identity"])
    atomic_json(temporary / "decider_config.json", native)
    atomic_json(temporary / "run_config.json", config)
    atomic_json(temporary / "progress.json", progress)
    torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "scaler": None, "precision": "bf16", "progress": progress,
                "config": config, "rng_by_rank": rng_by_rank}, temporary / "trainer_state.pt")
    hashes = {p.name: sha256_file(p) for p in sorted(temporary.iterdir()) if p.is_file()}
    atomic_json(temporary / "COMPLETE", {"stage": STAGE, "files_sha256": hashes})
    os.replace(temporary, final)
    return final


def validate_checkpoint(path):
    path = Path(path).resolve()
    seal = json.loads((path / "COMPLETE").read_text())
    required = {"adapter_model.safetensors", "adapter_config.json", "run_config.json", "progress.json", "trainer_state.pt"}
    if seal.get("stage") != STAGE or not required.issubset(seal.get("files_sha256", {})):
        raise ValueError("Checkpoint lacks complete resumable state")
    for name, digest in seal["files_sha256"].items():
        file = path / name
        if Path(name).name != name or not file.is_file() or sha256_file(file) != digest:
            raise ValueError(f"Checkpoint file changed: {name}")
    return seal


def ood_request(checkpoint, progress, ood_manifest_sha256):
    checkpoint = Path(checkpoint).resolve()
    return {"stage": STAGE, "status": "pending", "checkpoint": str(checkpoint),
            "checkpoint_progress_sha256": sha256_file(checkpoint / "progress.json"),
            "checkpoint_adapter_sha256": sha256_file(checkpoint / "adapter_model.safetensors"),
            "ood_manifest_sha256": ood_manifest_sha256, "update": progress["update"],
            "phase": progress["phase"], "phase_update": progress["phase_update"]}


def validate_ood_acknowledgement(request, acknowledgement):
    if acknowledgement.get("status") != "complete":
        raise ValueError("Checkpoint OOD evaluation has not completed")
    for key in ("stage", "checkpoint", "checkpoint_progress_sha256", "checkpoint_adapter_sha256", "ood_manifest_sha256", "update"):
        if acknowledgement.get(key) != request[key]:
            raise ValueError(f"OOD acknowledgement mismatch: {key}")
    result = Path(acknowledgement.get("results_path", ""))
    if not result.is_absolute() or not result.is_file() or sha256_file(result) != acknowledgement.get("results_sha256"):
        raise ValueError("OOD acknowledgement does not bind an existing complete result")


def validate_resume(saved, current):
    if saved != current:
        keys = sorted(key for key in set(saved) | set(current) if saved.get(key) != current.get(key))
        raise ValueError("Mixed experiment resume configuration changed: " + ", ".join(keys))
