"""Isolated MovieLens stage-two guards, rating metrics and checkpoint writer."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil

import numpy as np
import torch

from .runtime import (LORA_TARGETS, atomic_json, lr_factor, sha256_file,
                      validate_resume_config, write_training_state)

RATING_VALUES = [index / 2 for index in range(1, 11)]
STAGE = "movielens32m_enriched_stage2"
INITIAL_ADAPTER_SHA256 = "12aa863cb81a3a0f867deb0f6a824817f29cc56d9b0a0e41df156b9e15907c47"


def initial_adapter_identity(directory, model_identity):
    """Validate weights-only transfer without reading the old trainer_state.pt."""
    directory = Path(directory).resolve()
    names = ("COMPLETE", "adapter_model.safetensors", "adapter_config.json", "run_config.json", "progress.json")
    if any(not (directory / name).is_file() for name in names):
        raise ValueError("Stage two requires a COMPLETE initial LoRA checkpoint with provenance")
    if sha256_file(directory / "adapter_model.safetensors") != INITIAL_ADAPTER_SHA256:
        raise ValueError("Initial adapter does not match the pinned KuaiSAR epoch-two weights")
    if (directory / "initialization_provenance.json").is_file():
        names += ("initialization_provenance.json",)
    config = json.loads((directory / "run_config.json").read_text())
    progress = json.loads((directory / "progress.json").read_text())
    adapter = json.loads((directory / "adapter_config.json").read_text())
    if (config.get("adaptation") != "lora_only" or config.get("smoke") is not False
            or config.get("model_identity") != model_identity):
        raise ValueError("Initial adapter does not match the production Decider base identity")
    if (progress.get("update") != 6876 or progress.get("epoch") != 2
            or progress.get("next_batch") != 0 or progress.get("questions_seen") != 220000):
        raise ValueError("Expected the complete two-epoch KuaiSAR step 6876 initialization")
    if (adapter.get("peft_type") != "LORA" or adapter.get("r") != 16 or adapter.get("lora_alpha") != 32
            or adapter.get("lora_dropout") != .05 or set(adapter.get("target_modules", [])) != set(LORA_TARGETS)
            or adapter.get("bias") != "none" or adapter.get("modules_to_save") is not None):
        raise ValueError("Initial LoRA structure differs from the authorized r16/alpha32/dropout0.05 adapter")
    return {"path": str(directory), "files_sha256": {name: sha256_file(directory / name) for name in names},
            "source_progress": progress, "source_model_identity": config["model_identity"],
            "transfer": "adapter_weights_only", "source_optimizer_loaded": False,
            "source_scheduler_loaded": False, "source_progress_loaded": False, "source_rng_loaded": False}


def verify_loaded_adapter(model, directory):
    """Require every loaded trainable adapter tensor to equal the source on CPU."""
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file
    source = load_file(str(Path(directory) / "adapter_model.safetensors"), device="cpu")
    loaded = get_peft_model_state_dict(model.lm)
    if source.keys() != loaded.keys():
        raise ValueError("Loaded adapter tensor names differ from the source")
    for name, tensor in source.items():
        actual = loaded[name].detach().cpu()
        if actual.dtype != tensor.dtype or actual.shape != tensor.shape or not torch.equal(actual, tensor):
            raise ValueError(f"Loaded adapter tensor differs from source: {name}")
    return {"adapter_tensors_exactly_verified": len(source),
            "adapter_sha256": sha256_file(Path(directory) / "adapter_model.safetensors")}


def verify_cache(directory, manifest, *, full_hashes=True):
    directory = Path(directory).resolve()
    marker = json.loads((directory / "COMPLETE").read_text())
    if marker.get("manifest_sha256") != sha256_file(directory / "manifest.json"):
        raise ValueError("MovieLens cache COMPLETE and manifest disagree")
    if manifest.get("max_length") != 10000 or set(manifest.get("splits", {})) != {"train", "validation", "test"}:
        raise ValueError("MovieLens stage two requires the fixed 10000-token three-split cache")
    if manifest.get("rating_values", RATING_VALUES) != RATING_VALUES:
        raise ValueError("MovieLens rating options changed")
    verified = {}
    expected_keys = {"tokens", "token_offsets", "lengths", "slots", "golds", "nopts", "metadata", "metadata_offsets"}
    for split, count in (("train", 100000), ("validation", 10000), ("test", 10000)):
        spec = manifest["splits"][split]
        if spec["n_questions"] != count or set(spec["files"]) != expected_keys:
            raise ValueError(f"Unexpected MovieLens {split} cache count or wire format")
        verified[split] = {}
        for key, item in spec["files"].items():
            path = (directory / item["file"]).resolve()
            if not path.is_relative_to(directory) or path.stat().st_size != item["bytes"]:
                raise ValueError(f"Cache file escaped its directory or changed size: {split}/{key}")
            if full_hashes and sha256_file(path) != item["sha256"]:
                raise ValueError(f"Cache file checksum changed: {split}/{key}")
            verified[split][key] = item["sha256"]
        # This is data-integrity inspection, not evaluation; no test items reach the model.
        lengths = np.load(directory / spec["files"]["lengths"]["file"], mmap_mode="r")
        nopts = np.load(directory / spec["files"]["nopts"]["file"], mmap_mode="r")
        golds = np.load(directory / spec["files"]["golds"]["file"], mmap_mode="r")
        if (len(lengths) != count or len(golds) != count or len(nopts) != count
                or np.any(lengths <= 0) or np.any(lengths > 10000) or np.any(nopts != 10)
                or np.any(golds < 0) or np.any(golds > 9)):
            raise ValueError(f"Invalid {split} lengths, options or gold indexes")
        if np.bincount(golds.astype(np.int64), minlength=10).tolist() != [count // 10] * 10:
            raise ValueError(f"MovieLens {split} is not exactly balanced over all ten ratings")
    return verified


def verify_base_files(model_path, model_identity, manifest, project_root):
    """Bind actual base weights and tokenizer bytes to the frozen official v8 lock."""
    model_path, project_root = Path(model_path).resolve(), Path(project_root).resolve()
    lock_path = project_root / "configs/decider_model_lock.json"
    if sha256_file(lock_path) != model_identity["model_lock_sha256"]:
        raise ValueError("Decider model lock changed")
    lock = json.loads(lock_path.read_text())
    if Path(lock["model_path"]).resolve() != model_path or lock["tag"] != "v8":
        raise ValueError("Model path is not the pinned Decider v8 base")
    required = {name for name in lock["files"] if name.endswith(".safetensors")}
    required.update(("config.json", "decider_config.json", "tokenizer.json", "tokenizer_config.json"))
    actual = {}
    for name in sorted(required):
        entry = lock["files"][name]; path = model_path / name
        if path.stat().st_size != entry["bytes"] or sha256_file(path) != entry["sha256"]:
            raise ValueError(f"Pinned base model file changed: {name}")
        actual[name] = entry["sha256"]
    for name, digest in manifest.get("tokenizer_files_sha256", {}).items():
        if sha256_file(model_path / name) != digest:
            raise ValueError(f"Training cache tokenizer differs from the base: {name}")
    return actual


def validate_stage2_resume(saved, current):
    validate_resume_config(saved, current)
    for key in ("stage", "init_adapter_identity", "base_files_sha256", "rating_values", "max_length", "eval_before_training"):
        if key not in saved or saved[key] != current.get(key):
            raise ValueError(f"MovieLens stage-two resume mismatch: {key}")
    if saved.get("stage") != STAGE:
        raise ValueError("Cannot resume a different training stage")


def fresh_progress():
    return {"update": 0, "epoch": 0, "next_batch": 0, "questions_seen": 0, "tokens_seen": 0,
            "best_nll": None, "best_step": None, "last_eval_step": None, "epoch_endpoint": False}


def fresh_optimizer(model, lr, warmup, total_updates):
    optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad],
                                  lr=lr, betas=(.9, .95), weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_factor(step, warmup, total_updates))
    if optimizer.state or scheduler.last_epoch != 0:
        raise RuntimeError("Stage-two optimizer and scheduler must start fresh")
    return optimizer, scheduler, fresh_progress()


def prune_stage2_checkpoints(directory, keep_last, best_step=None):
    """Retain baseline, every completed validation and epoch endpoint permanently."""
    entries = []
    for path in Path(directory).glob("step_*"):
        if (path / "COMPLETE").exists():
            progress = json.loads((path / "progress.json").read_text())
            entries.append((progress["update"], path, progress))
    entries.sort()
    recent = {path for _, path, _ in entries[-max(1, keep_last):]}
    removed = []
    for update, path, progress in entries:
        major = update == 0 or progress.get("epoch_endpoint") or progress.get("last_eval_step") == update
        if not major and path not in recent and update != best_step:
            shutil.rmtree(path); removed.append(str(path))
    return removed


def final_test_checkpoints(run):
    """Select final and validation-best weights only after the full stage is done."""
    run = Path(run).resolve()
    finished = json.loads((run / "FINISHED.json").read_text())
    config = json.loads((run / "run_config.json").read_text())
    progress = finished["progress"]
    if (config.get("stage") != STAGE or config.get("smoke") is not False
            or config.get("epochs") != 2 or config.get("n_train") != 100000
            or progress.get("update") != 6250 or progress.get("epoch") != 2
            or progress.get("next_batch") != 0 or progress.get("questions_seen") != 200000):
        raise ValueError("Final test evaluation requires a completed, non-smoke two-epoch MovieLens run")
    selected = []
    for role, pointer in (("final", "latest_checkpoint.txt"), ("best", "best_checkpoint.txt")):
        checkpoint = Path((run / pointer).read_text().strip()).resolve()
        if checkpoint.parent.parent != run or not (checkpoint / "COMPLETE").exists():
            raise ValueError("Final/best pointer does not refer to a complete checkpoint in this stage")
        saved_progress = json.loads((checkpoint / "progress.json").read_text())
        expected_step = 6250 if role == "final" else progress["best_step"]
        if saved_progress["update"] != expected_step:
            raise ValueError(f"{role} pointer does not match completed training progress")
        if role == "final" and (checkpoint != Path(finished["checkpoint"]).resolve() or saved_progress != progress):
            raise ValueError("Final checkpoint differs from the FINISHED marker")
        sha = sha256_file(checkpoint / "adapter_model.safetensors")
        previous = next((item for item in selected if item["adapter_sha256"] == sha), None)
        if previous is not None:
            previous["roles"].append(role)
        else:
            selected.append({"roles": [role], "checkpoint": str(checkpoint),
                             "step": saved_progress["update"], "adapter_sha256": sha})
    return selected


def pearson(first, second):
    first, second = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    centered_a, centered_b = first - first.mean(), second - second.mean()
    denominator = np.linalg.norm(centered_a) * np.linalg.norm(centered_b)
    return float(np.dot(centered_a, centered_b) / denominator) if denominator else None


def summarize_rating_predictions(records):
    if not records:
        raise ValueError("Cannot summarize an empty rating evaluation")
    p = np.asarray([row["probabilities"] for row in records], dtype=np.float64)
    labels = np.asarray([row["label"] for row in records], dtype=np.int64)
    if (p.shape != (len(records), 10) or not np.isfinite(p).all() or np.any(p < 0)
            or not np.allclose(p.sum(axis=1), 1, atol=1e-5) or np.any(labels < 0) or np.any(labels > 9)):
        raise ValueError("Invalid ten-rating probabilities or labels")
    nll = np.asarray([row["nll"] for row in records], dtype=np.float64)
    if not np.isfinite(nll).all():
        raise ValueError("Rating NLL must be finite")
    predictions = p.argmax(axis=1)
    matrix = np.zeros((10, 10), dtype=np.int64)
    np.add.at(matrix, (labels, predictions), 1)
    values = np.asarray(RATING_VALUES)
    gold, predicted, expected = values[labels], values[predictions], p @ values
    classes = []
    for index, value in enumerate(RATING_VALUES):
        tp, support, predicted_count = int(matrix[index, index]), int(matrix[index].sum()), int(matrix[:, index].sum())
        classes.append({"rating": value, "support": support, "predicted_count": predicted_count,
                        "precision": tp / predicted_count if predicted_count else 0.0,
                        "recall": tp / support if support else 0.0,
                        "f1": 2 * tp / (support + predicted_count) if support + predicted_count else 0.0})
    accuracy = float((predictions == labels).mean())
    return {"n_questions": len(records), "nll": float(nll.mean()), "accuracy": accuracy,
            "macro_f1": float(np.mean([entry["f1"] for entry in classes])),
            "classification_summary": {"n_questions": len(records), "correct_questions": int(np.trace(matrix)),
                                       "accuracy": accuracy, "macro_f1": float(np.mean([entry["f1"] for entry in classes]))},
            "rating_values": RATING_VALUES, "confusion_matrix": matrix.tolist(), "per_class": classes,
            "mae": float(np.abs(predicted - gold).mean()), "rmse": float(np.sqrt(np.mean((predicted - gold) ** 2))),
            "pearson_argmax": pearson(predicted, gold), "pearson_expected": pearson(expected, gold),
            "expected_rating_mae": float(np.abs(expected - gold).mean()),
            "prediction_stage": "uncalibrated", "temperature": 1.0,
            "protocol": {"decision": "argmax", "expected_rating": "sum(rating * raw_probability)",
                         "macro_f1_classes": "all_ten_fixed_classes", "selection_metric": "validation_nll",
                         "test_used_for_training_or_selection": False}}


def save_stage2_checkpoint(model, optimizer, scheduler, progress, config, rng_by_rank, directory, base_model):
    """Same atomic checkpoint protocol as runtime, with accurate stage metadata."""
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    name = f"step_{progress['update']:08d}"
    final = directory / name
    if final.exists():
        if not (final / "COMPLETE").exists():
            raise RuntimeError(f"Incomplete checkpoint already exists: {final}")
        validate_stage2_resume(json.loads((final / "run_config.json").read_text()), config)
        write_training_state(final, optimizer, scheduler, progress, config, rng_by_rank)
        return final
    temporary = directory / (name + f".tmp.{os.getpid()}"); temporary.mkdir()
    model.lm.save_pretrained(temporary, safe_serialization=True, save_embedding_layers=False)
    model.tok.save_pretrained(temporary)
    source = Path(base_model) / "decider_config.json"
    decider_config = json.loads(source.read_text()) if source.exists() else {}
    decider_config.update(temperature=1.0, temperature_schema_first=1.0, isolated_levels=False,
                          adapted=True, adaptation="MovieLens 32M enriched balanced ten-rating stage-two LoRA CE",
                          base_model_local=str(Path(base_model).resolve()), base_model_identity=config["model_identity"],
                          training_stage=STAGE, rating_values=RATING_VALUES, max_training_length=10000)
    atomic_json(temporary / "decider_config.json", decider_config)
    atomic_json(temporary / "run_config.json", config)
    write_training_state(temporary, optimizer, scheduler, progress, config, rng_by_rank)
    (temporary / "COMPLETE").write_text("complete\n")
    os.replace(temporary, final)
    return final
