"""Exact-question batching, native Decider loading, metrics, and checkpoint helpers."""

from collections import defaultdict
import ast
from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
import types

import numpy as np
import torch


RESUME_FIELDS = (
    "model_identity", "data_sha256", "upstream_revision", "source_sha256", "epochs", "seed", "world_size",
    "global_batch", "micro_max_rows", "micro_max_tokens", "lr", "warmup", "weight_decay",
    "betas", "precision", "objective", "n_train", "n_validation", "total_updates", "smoke",
    "lora_r", "lora_alpha", "lora_dropout", "lora_targets",
    "validation_sha256", "eval_micro_max_rows", "eval_micro_max_tokens", "gradient_checkpointing",
)
LORA_TARGETS = (
    "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_safe(value):
    """HF loading diagnostics contain sets in Transformers 5; preserve their entries."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        return [json_safe(item) for item in sorted(value, key=str)]
    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    return value


def _definition_fingerprints(path, names):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    result = {}
    for name in names:
        matches = [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name]
        if len(matches) != 1:
            raise ValueError(f"Ambiguous or absent baseline implementation: {name} in {path}")
        result[name] = hashlib.sha256(ast.dump(matches[0], include_attributes=False).encode()).hexdigest()
    return result


def _require_equivalent(actual, expected, location):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError(f"Zero-shot result mismatch: {location}")
        for key, value in expected.items():
            _require_equivalent(actual[key], value, f"{location}.{key}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"Zero-shot result mismatch: {location}")
        for index, value in enumerate(expected):
            _require_equivalent(actual[index], value, f"{location}[{index}]")
    elif isinstance(expected, float):
        if not isinstance(actual, (float, int)) or not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError(f"Zero-shot result mismatch: {location}")
    elif actual != expected:
        raise ValueError(f"Zero-shot result mismatch: {location}")


def validate_zero_shot_import(old_run, config, project_root):
    """Read-only preflight; accepts only a complete, equivalent, raw 20190-question baseline."""
    old_run, project_root = Path(old_run).resolve(), Path(project_root).resolve()
    old_config_path = old_run / "run_config.json"
    old_config = json.loads(old_config_path.read_text())
    metrics_path = old_run / "evaluations" / "validation_step00000000.json"
    predictions_path = metrics_path.with_name(metrics_path.stem + "_predictions.jsonl")
    if not metrics_path.is_file() or not predictions_path.is_file():
        raise ValueError("Complete step-0 zero-shot metrics and predictions are not ready")
    metrics_bytes = metrics_path.read_bytes()
    metrics = json.loads(metrics_bytes)
    predictions_sha256 = sha256_file(predictions_path)
    for cfg in (old_config, config):
        if cfg.get("resume") or cfg.get("smoke") is not False or cfg.get("n_validation") != 20190 or cfg.get("validation_limit"):
            raise ValueError("Zero-shot reuse requires fresh full-20190, non-smoke runs")
    identity_fields = ("model_identity", "upstream_revision", "precision", "temperature", "isolated_levels",
                       "lora_r", "lora_alpha", "lora_dropout", "lora_targets", "adaptation",
                       "world_size", "micro_max_rows", "micro_max_tokens")
    for key in identity_fields:
        if key not in old_config or old_config[key] != config.get(key):
            raise ValueError(f"Zero-shot model/protocol mismatch: {key}")
    if config["temperature"] != 1.0 or config["isolated_levels"] is not False or config["adaptation"] != "lora_only":
        raise ValueError("Zero-shot protocol must be native non-isolated T=1 LoRA with an unchanged base")
    lock_sha = config["model_identity"].get("model_lock_sha256")
    old_lock_path = old_run / "provenance" / "configs" / "decider_model_lock.json"
    current_lock_path = project_root / "configs" / "decider_model_lock.json"
    if not lock_sha or any(sha256_file(path) != lock_sha for path in (old_lock_path, current_lock_path)):
        raise ValueError("Zero-shot pinned model lock mismatch")
    lock = json.loads(current_lock_path.read_text())
    if (lock.get("repo_id"), lock.get("tag"), lock.get("revision")) != (
        "Mapika/decider-2b", "v8", "7789eb65d5cf519737608e218fa88819bddea0af"
    ):
        raise ValueError("Zero-shot reuse is restricted to the pinned non-RL Decider v8 release")
    checks = {"update": 0, "stage": "zero_shot", "initial_base_equivalent": True, "smoke": False,
              "temperature": 1.0, "prediction_stage": "uncalibrated", "split": "validation",
              "n_questions": 20190, "evaluated_records": 20190}
    for key, expected in checks.items():
        if key not in metrics or metrics[key] != expected or (isinstance(expected, bool) and metrics[key] is not expected):
            raise ValueError(f"Not a complete pristine zero-shot result: {key}")
    guarded_sources = {
        "src/decider_usersim/runtime.py": ("native_slot_logits", "attach_lora", "load_decision_model", "json_safe",
                                          "summarize_predictions", "validate_item", "microbatches"),
        "scripts/train_decider_ddp.py": ("evaluate",),
        "src/decider_usersim/data.py": ("TokenizedQuestions",),
    }
    ast_checks = {}
    for relative, definitions in guarded_sources.items():
        old_source, current_source = old_run / "provenance" / relative, project_root / relative
        if sha256_file(old_source) != old_config["source_sha256"].get(relative):
            raise ValueError(f"Old source provenance changed: {relative}")
        if sha256_file(current_source) != config["source_sha256"].get(relative):
            raise ValueError(f"Current source provenance changed: {relative}")
        old_ast = _definition_fingerprints(old_source, definitions)
        if old_ast != _definition_fingerprints(current_source, definitions):
            raise ValueError(f"Zero-shot forward/evaluation implementation changed: {relative}")
        ast_checks[relative] = old_ast
    manifests, data_dirs = [], []
    for cfg in (old_config, config):
        directory = Path(cfg["data"])
        if not directory.is_absolute():
            directory = project_root / directory
        if not (directory / "COMPLETE").is_file() or sha256_file(directory / "manifest.json") != cfg["data_sha256"]:
            raise ValueError("Zero-shot validation cache is incomplete or its manifest changed")
        manifest = json.loads((directory / "manifest.json").read_text())
        if manifest != cfg["data_manifest"]:
            raise ValueError("Zero-shot saved data manifest differs from cache")
        validation = manifest["splits"]["validation"]
        if validation.get("n_questions") != 20190 or validation.get("n_records") != 20190:
            raise ValueError("Zero-shot validation must contain all 20190 questions")
        manifests.append(manifest); data_dirs.append(directory)
    protocol_fields = ("tokenizer_files_sha256", "tokenizer_class", "pad_token_id", "max_length", "layout",
                       "prompt_order", "isolated", "option_order", "augmentation", "record_unit",
                       "truncation", "context_order", "source_question_ids", "action_keys", "decider_repository_head")
    for key in protocol_fields:
        if key not in manifests[0] or manifests[0][key] != manifests[1].get(key):
            raise ValueError(f"Zero-shot native input/option protocol mismatch: {key}")
    if manifests[1]["option_order"] != "canonical; no shuffle or subsampling" or manifests[1]["isolated"] is not False:
        raise ValueError("Zero-shot options must remain canonical and non-isolated")
    old_files, new_files = (manifest["splits"]["validation"]["files"] for manifest in manifests)
    if old_files.keys() != new_files.keys() or not {"tokens", "token_offsets", "lengths", "slots", "golds", "nopts", "metadata", "metadata_offsets"}.issubset(new_files):
        raise ValueError("Zero-shot validation file inventory changed")
    verified_files = {}
    for name in old_files:
        old_entry, new_entry = old_files[name], new_files[name]
        if old_entry["sha256"] != new_entry["sha256"] or old_entry["bytes"] != new_entry["bytes"]:
            raise ValueError(f"Zero-shot validation file differs: {name}")
        for directory, entry in zip(data_dirs, (old_entry, new_entry)):
            path = (directory / entry["file"]).resolve()
            if not path.is_relative_to(directory.resolve()) or path.stat().st_size != entry["bytes"] or sha256_file(path) != entry["sha256"]:
                raise ValueError(f"Zero-shot actual validation file checksum mismatch: {name}")
        verified_files[name] = old_entry["sha256"]
    golds = np.load(data_dirs[1] / new_files["golds"]["file"], mmap_mode="r")
    nopts = np.load(data_dirs[1] / new_files["nopts"]["file"], mmap_mode="r")
    records = []
    with predictions_path.open() as predictions, (data_dirs[1] / new_files["metadata"]["file"]).open() as metadata_file:
        for index, line in enumerate(predictions):
            if index >= 20190:
                raise ValueError("Zero-shot prediction coverage exceeds validation")
            record, cached = json.loads(line), json.loads(metadata_file.readline())
            if (record.get("index") != index or record.get("ex_id") != str(cached["ex_id"])
                    or record.get("label") != int(golds[index]) or record.get("action") != cached["task"]
                    or record.get("metadata") != cached["metadata"] or record.get("domain") != "kuaisar"):
                raise ValueError(f"Zero-shot prediction identity/label/coverage mismatch at {index}")
            z = np.asarray(record["logits"], dtype=float); p = np.asarray(record["probabilities"], dtype=float)
            if z.shape != (int(nopts[index]),) or p.shape != z.shape or not np.isfinite(z).all() or not np.isfinite(p).all():
                raise ValueError("Zero-shot prediction logits/probabilities are invalid")
            logp = z - z.max() - np.log(np.exp(z - z.max()).sum())
            if not np.allclose(p, np.exp(logp), rtol=2e-5, atol=2e-7) or not math.isclose(record["nll"], -logp[int(golds[index])], rel_tol=2e-5, abs_tol=2e-6):
                raise ValueError("Zero-shot probabilities/NLL disagree with raw T=1 logits")
            records.append(record)
        if len(records) != 20190 or metadata_file.readline():
            raise ValueError("Zero-shot prediction coverage is incomplete")
    rebuilt = summarize_predictions(records)
    for key, value in rebuilt.items():
        _require_equivalent(metrics.get(key), value, key)
    if sha256_file(predictions_path) != predictions_sha256 or metrics_path.read_bytes() != metrics_bytes:
        raise ValueError("Zero-shot source artifacts changed during verification")
    provenance = {
        "source_run": str(old_run), "source_metrics": str(metrics_path), "source_predictions": str(predictions_path),
        "source_run_config_sha256": sha256_file(old_config_path), "source_metrics_sha256": hashlib.sha256(metrics_bytes).hexdigest(),
        "source_predictions_sha256": predictions_sha256, "validation_file_sha256": verified_files,
        "definition_ast_sha256": ast_checks, "model_identity": config["model_identity"],
        "questions": 20190, "temperature": 1.0, "adapter_or_optimizer_reused": False,
        "equivalence_basis": "Pinned v8 model, identical complete validation cache, native forward/evaluate AST, verified raw predictions and metrics",
    }
    return {"metrics": metrics, "predictions_path": str(predictions_path), "provenance": provenance}


def import_zero_shot_result(package, output):
    """Publish only fully verified evaluation artifacts; never load source training state."""
    output = Path(output)
    directory = output / "evaluations"
    directory.mkdir(parents=True, exist_ok=True)
    metrics_path = directory / "validation_step00000000.json"
    predictions_path = directory / "validation_step00000000_predictions.jsonl"
    if metrics_path.exists() or predictions_path.exists():
        raise ValueError("Fresh zero-shot import refuses to replace existing evaluation artifacts")
    temporary = predictions_path.with_suffix(".jsonl.tmp")
    shutil.copyfile(package["predictions_path"], temporary)
    if sha256_file(temporary) != package["provenance"]["source_predictions_sha256"]:
        temporary.unlink()
        raise ValueError("Source zero-shot predictions changed after verification")
    os.replace(temporary, predictions_path)
    provenance = {**package["provenance"], "imported_at": datetime.now().astimezone().isoformat(timespec="seconds")}
    metrics = {**package["metrics"], "zero_shot_import": provenance}
    atomic_json(output / "zero_shot_import.json", provenance)
    atomic_json(metrics_path, metrics)
    return metrics


def assert_zero_lora(model):
    matrices = [p for name, p in model.named_parameters() if ".lora_B." in name]
    if not matrices or any(bool(torch.count_nonzero(p).item()) for p in matrices):
        raise ValueError("Zero-shot import requires freshly initialized zero LoRA B matrices")


def configure_gradient_checkpointing(model, setting):
    if setting not in ("on", "off"):
        raise ValueError("gradient_checkpointing must be on or off")
    base = model.lm.get_base_model() if hasattr(model.lm, "get_base_model") else model.lm
    if setting == "on":
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        base.gradient_checkpointing_disable()
    base.config.use_cache = False


def _training_definition_fingerprints(path):
    tree = ast.parse(Path(path).read_text())
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    selected = {}
    for node in main.body:
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and node.target.id == "epoch":
            selected["epoch_loop"] = node
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in ("optimizer", "scheduler"):
                    selected[target.id] = node
    if selected.keys() != {"epoch_loop", "optimizer", "scheduler"}:
        raise ValueError("Cannot identify the unchanged optimizer/scheduler/epoch-loop implementation")
    return {key: hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()
            for key, node in selected.items()}


def validate_balanced_validation(config, project_root):
    project_root = Path(project_root)
    directory = Path(config["validation_data"])
    if not directory.is_absolute():
        directory = project_root / directory
    if not (directory / "COMPLETE").exists() or sha256_file(directory / "manifest.json") != config["validation_sha256"]:
        raise ValueError("Balanced validation cache is incomplete or its manifest changed")
    if json.loads((directory / "COMPLETE").read_text()).get("manifest_sha256") != config["validation_sha256"]:
        raise ValueError("Balanced validation COMPLETE manifest checksum mismatch")
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest != config["validation_manifest"]:
        raise ValueError("Balanced validation manifest differs from configured manifest")
    train_manifest = config["data_manifest"]
    protocol_fields = ("tokenizer_files_sha256", "tokenizer_class", "pad_token_id", "max_length", "layout",
                       "prompt_order", "isolated", "option_order", "augmentation", "record_unit",
                       "truncation", "context_order", "decider_repository_head", "token_dtype",
                       "token_offset_unit", "metadata_offset_unit")
    for key in protocol_fields:
        if key not in train_manifest or train_manifest[key] != manifest.get(key):
            raise ValueError(f"Balanced validation native input/option protocol mismatch: {key}")
    if (manifest["option_order"] != "canonical; no shuffle or subsampling" or manifest["isolated"] is not False
            or manifest["max_length"] != 8192 or manifest["augmentation"] != "none"):
        raise ValueError("Balanced validation must preserve native canonical non-isolated 8k inputs")
    if manifest.get("protocol_reference_manifest_sha256") != config["data_sha256"]:
        raise ValueError("Balanced validation training-protocol reference changed")
    if set(manifest["splits"]) != {"validation"}:
        raise ValueError("External balanced validation cache must contain only the validation split")
    split = manifest["splits"]["validation"]
    if config["n_validation"] != 19996 or split["n_questions"] != 19996 or split["n_records"] != 19996:
        raise ValueError("Balanced validation requires exactly 19996 questions")
    binary = {"click", "like", "follow", "share", "complete_view", "short_view", "over_duration", "long_view"}
    action_keys = binary | {"watch_time", "watch_ratio"}
    if set(split["labels"]) != action_keys or set(manifest["action_keys"]) != action_keys:
        raise ValueError("Balanced validation action set differs")
    source_qids = {key: train_manifest["source_question_ids"][key] for key in action_keys}
    if manifest.get("source_question_ids") != source_qids:
        raise ValueError("Balanced validation source question IDs differ from training")
    source = Path(manifest["source_directory"])
    if not source.is_absolute():
        source = project_root / source
    if (not (source / "COMPLETE").is_file()
            or sha256_file(source / "manifest.json") != manifest["source_manifest_sha256"]
            or json.loads((source / "COMPLETE").read_text()).get("manifest_sha256") != manifest["source_manifest_sha256"]):
        raise ValueError("Balanced validation raw-source provenance is incomplete or changed")
    raw_manifest = json.loads((source / "manifest.json").read_text())
    if (raw_manifest.get("source_split") != "validation" or set(raw_manifest["splits"]) != {"validation"}
            or raw_manifest.get("source_question_ids") != source_qids
            or raw_manifest["splits"]["validation"].get("n_questions") != 19996):
        raise ValueError("Balanced validation must originate exclusively from the held-out validation split")
    original_source = Path(raw_manifest["source_directory"])
    if not original_source.is_absolute():
        original_source = project_root / original_source
    if sha256_file(original_source / "manifest.json") != raw_manifest["source_manifest_sha256"]:
        raise ValueError("Balanced validation original held-out source manifest changed")
    for name, entry in split["labels"].items():
        expected = [1000, 1000] if name in binary else [333] * 6
        if entry["class_counts"] != expected:
            raise ValueError(f"Validation class counts are not balanced: {name}")
    for name, entry in split["files"].items():
        path = (directory / entry["file"]).resolve()
        if not path.is_relative_to(directory.resolve()) or path.stat().st_size != entry["bytes"] or sha256_file(path) != entry["sha256"]:
            raise ValueError(f"Actual balanced validation checksum mismatch: {name}")
    return {name: entry["sha256"] for name, entry in split["files"].items()}


def validate_migration_checkpoint(checkpoint, config, project_root):
    """An explicit migration relaxes validation/memory settings, never training identity."""
    checkpoint, project_root = Path(checkpoint).resolve(), Path(project_root).resolve()
    if not (checkpoint / "COMPLETE").exists() or not (checkpoint / "trainer_state.pt").is_file():
        raise ValueError("Migration requires a COMPLETE resumable training checkpoint")
    old = json.loads((checkpoint / "run_config.json").read_text())
    if old.get("baseline_only") or old.get("smoke") is not False or config.get("smoke") is not False:
        raise ValueError("Baseline-only/smoke checkpoints cannot be migrated")
    allowed = {"micro_max_rows", "micro_max_tokens", "n_validation", "source_sha256", "validation_sha256",
               "eval_micro_max_rows", "eval_micro_max_tokens", "gradient_checkpointing"}
    for key in RESUME_FIELDS:
        if key not in allowed and (key not in old or old[key] != config.get(key)):
            raise ValueError(f"Migration would change protected training configuration: {key}")
    for key in ("adaptation", "temperature", "isolated_levels", "all_parameters_trainable"):
        if old.get(key) != config.get(key):
            raise ValueError(f"Migration would change model protocol: {key}")
    if config["n_train"] != 110000 or config["epochs"] != 4 or config["global_batch"] != 32:
        raise ValueError("Migration must preserve the authorized 110000 questions, global batch 32, and four epochs")
    source_run = checkpoint.parent.parent
    source_config = json.loads((source_run / "run_config.json").read_text())
    if old["source_sha256"] != source_config["source_sha256"] or old["data_sha256"] != source_config["data_sha256"]:
        raise ValueError("Checkpoint does not match source-run provenance")
    source_checks = {}
    definitions = {
        "src/decider_usersim/runtime.py": ("epoch_order", "global_batches", "microbatches", "question_loss_weight",
                                          "validate_item", "native_slot_logits", "attach_lora", "load_decision_model",
                                          "capture_rng", "restore_rng", "lr_factor", "summarize_predictions"),
        "src/decider_usersim/data.py": ("TokenizedQuestions",),
    }
    for relative in ("src/decider_usersim/runtime.py", "src/decider_usersim/data.py", "scripts/train_decider_ddp.py"):
        previous, current = source_run / "provenance" / relative, project_root / relative
        if sha256_file(previous) != old["source_sha256"].get(relative) or sha256_file(current) != config["source_sha256"].get(relative):
            raise ValueError(f"Migration source-file provenance failed: {relative}")
        extractor = (lambda p: _definition_fingerprints(p, definitions[relative])) if relative in definitions else _training_definition_fingerprints
        prior_ast, current_ast = extractor(previous), extractor(current)
        if prior_ast != current_ast:
            raise ValueError(f"Migration changes protected training/forward implementation: {relative}")
        source_checks[relative] = prior_ast
    # Verify the actual cache, including tokens and row identities, rather than trusting only a manifest.
    train_hashes, verified_paths = {}, {}
    for cfg in (old, config):
        directory = Path(cfg["data"])
        if not directory.is_absolute():
            directory = project_root / directory
        if not (directory / "COMPLETE").exists() or sha256_file(directory / "manifest.json") != cfg["data_sha256"]:
            raise ValueError("Migration training-cache manifest changed or is incomplete")
        manifest = json.loads((directory / "manifest.json").read_text())
        if manifest != cfg["data_manifest"] or manifest["splits"]["train"]["n_questions"] != config["n_train"]:
            raise ValueError("Migration training manifest/size changed")
        for name, entry in manifest["splits"]["train"]["files"].items():
            path = (directory / entry["file"]).resolve()
            if not path.is_relative_to(directory.resolve()) or path.stat().st_size != entry["bytes"]:
                raise ValueError(f"Migration training-cache file changed: {name}")
            actual = verified_paths.setdefault(path, None)
            if actual is None:
                actual = verified_paths[path] = sha256_file(path)
            if actual != entry["sha256"] or (name in train_hashes and train_hashes[name] != actual):
                raise ValueError(f"Migration actual training-cache SHA mismatch: {name}")
            train_hashes[name] = actual
    validation_hashes = validate_balanced_validation(config, project_root)
    changed = {key: {"old": old.get(key, "on" if key == "gradient_checkpointing" else None), "new": config.get(key)}
               for key in ("micro_max_rows", "micro_max_tokens", "eval_micro_max_rows", "eval_micro_max_tokens",
                           "gradient_checkpointing", "n_validation", "validation_sha256") if old.get(key) != config.get(key)}
    return {"source_checkpoint": str(checkpoint), "source_run": str(source_run), "source_config": old,
            "source_adapter_sha256": sha256_file(checkpoint / "adapter_model.safetensors"),
            "source_trainer_state_sha256": sha256_file(checkpoint / "trainer_state.pt"),
            "actual_train_files_sha256": train_hashes, "new_validation_files_sha256": validation_hashes,
            "protected_definition_ast_sha256": source_checks, "allowed_configuration_changes": changed,
            "training_progress_and_optimizer_retained": True,
            "numerical_reproducibility": "Changing microbatch shape or activation checkpointing can change rounding/dropout paths; bitwise equivalence is not promised"}


def state_fingerprint(value):
    digest = hashlib.sha256()
    def visit(item):
        if torch.is_tensor(item):
            array = item.detach().cpu().contiguous()
            digest.update(str((str(array.dtype), tuple(array.shape))).encode())
            digest.update(array.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, np.ndarray):
            digest.update(str((str(item.dtype), item.shape)).encode()); digest.update(item.tobytes())
        elif isinstance(item, dict):
            for key in sorted(item, key=str):
                visit(key); visit(item[key])
        elif isinstance(item, (tuple, list)):
            digest.update(type(item).__name__.encode())
            for child in item:
                visit(child)
        else:
            digest.update(repr(item).encode())
    visit(value)
    return digest.hexdigest()


@contextmanager
def original_base_for_evaluation(model):
    """Zero only LoRA B, restoring every trained B and per-rank RNG even on failure."""
    rng, training = capture_rng(), model.training
    if any(p.requires_grad and ".lora_A." not in name and ".lora_B." not in name for name, p in model.named_parameters()):
        raise ValueError("A raw-base baseline requires every non-LoRA parameter to be frozen")
    matrices = [(name, p, p.detach().cpu().clone()) for name, p in model.named_parameters() if ".lora_B." in name]
    if not matrices:
        raise ValueError("No LoRA B matrices found")
    try:
        with torch.no_grad():
            for _, parameter, _ in matrices:
                parameter.zero_()
        model.eval(); assert_zero_lora(model)
        yield
    finally:
        with torch.no_grad():
            for name, parameter, original in matrices:
                parameter.copy_(original)
                if not torch.equal(parameter.detach().cpu(), original):
                    raise RuntimeError(f"Trained LoRA restoration failed: {name}")
        model.train(training); restore_rng(rng)


def save_baseline_checkpoint(model, config, directory, base_model):
    """An evaluation-only zero-B adapter, deliberately without a resumable optimizer."""
    assert_zero_lora(model)
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    final = directory / "step_00000000"
    native = json.loads((Path(base_model) / "decider_config.json").read_text()) if (Path(base_model) / "decider_config.json").exists() else {}
    native = {**native, "temperature": 1.0, "temperature_schema_first": 1.0,
              "isolated_levels": False, "baseline_only": True, "base_model_local": str(Path(base_model).resolve())}
    if final.exists():
        from peft import PeftConfig, get_peft_model_state_dict
        from safetensors.torch import load_file

        previous = json.loads((final / "run_config.json").read_text())
        if not (final / "COMPLETE").exists() or not previous.get("baseline_only"):
            raise ValueError("An incomplete or non-baseline checkpoint already exists")
        validate_resume_config(previous, config)
        for key in ("validation_manifest", "temperature", "isolated_levels", "adaptation"):
            if previous.get(key) != config.get(key):
                raise ValueError(f"Existing baseline model/validation protocol mismatch: {key}")
        if json.loads((final / "decider_config.json").read_text()) != native or (final / "trainer_state.pt").exists():
            raise ValueError("Existing baseline native metadata or non-resumable status differs")
        expected_peft = json_safe(model.lm.peft_config["default"].to_dict())
        expected_peft["inference_mode"] = True
        if json_safe(PeftConfig.from_pretrained(final).to_dict()) != expected_peft:
            raise ValueError("Existing baseline adapter configuration differs")
        existing = load_file(final / "adapter_model.safetensors", device="cpu")
        expected = get_peft_model_state_dict(model.lm, save_embedding_layers=False)
        if existing.keys() != expected.keys() or any(
            existing[name].dtype != tensor.dtype or existing[name].shape != tensor.shape
            or not torch.equal(existing[name], tensor.detach().cpu()) for name, tensor in expected.items()
        ):
            raise ValueError("Existing baseline adapter tensors differ from the restored zero-B baseline")
        return final
    temporary = directory / f"step_00000000.tmp.{os.getpid()}"; temporary.mkdir()
    model.lm.save_pretrained(temporary, safe_serialization=True, save_embedding_layers=False)
    model.tok.save_pretrained(temporary)
    atomic_json(temporary / "run_config.json", {**config, "baseline_only": True})
    atomic_json(temporary / "progress.json", {"update": 0, "baseline_only": True})
    atomic_json(temporary / "decider_config.json", native)
    (temporary / "COMPLETE").write_text("evaluation-only baseline; not resumable\n")
    os.replace(temporary, final)
    return final


def epoch_order(size, seed, epoch):
    if size <= 0 or epoch < 0:
        raise ValueError("Nonempty data and nonnegative epoch required")
    return torch.randperm(size, generator=torch.Generator().manual_seed(seed + epoch)).tolist()


def global_batches(order, batch_size, start_batch=0):
    if batch_size < 1 or not 0 <= start_batch <= math.ceil(len(order) / batch_size):
        raise ValueError("Invalid batch size or resume cursor")
    for start in range(start_batch * batch_size, len(order), batch_size):
        yield start // batch_size, order[start:start + batch_size]


def microbatches(indices, lengths, max_rows, max_tokens):
    """Length-sort within an update; budgets account for upstream 64-token padding."""
    if max_rows < 1 or max_tokens < 64:
        raise ValueError("Invalid microbatch limits")
    group, longest = [], 0
    for index in sorted(indices, key=lambda i: int(lengths[i])):
        length = 64 * math.ceil(int(lengths[index]) / 64)
        if length <= 0 or length > max_tokens:
            raise ValueError(f"Question {index} padded length {length} exceeds token budget {max_tokens}")
        if group and (len(group) == max_rows or (len(group) + 1) * max(longest, length) > max_tokens):
            yield group
            group, longest = [], 0
        group.append(index)
        longest = max(longest, length)
    if group:
        yield group


def question_loss_weight(local_questions, global_questions, world_size):
    """Multiply an upstream microbatch-mean CE before DDP averages rank gradients."""
    if local_questions < 0 or global_questions <= 0 or world_size <= 0:
        raise ValueError("Invalid question counts")
    return local_questions * world_size / global_questions


def validate_item(item):
    if any(len(item[key]) != 1 for key in ("slots", "golds", "nopts")):
        raise ValueError("This exact-question trainer requires one slot per record")
    if not 0 <= item["golds"][0] < item["nopts"][0]:
        raise ValueError("Missing or invalid training label")
    if not 0 <= item["slots"][0] < len(item["ids"]):
        raise ValueError("Invalid native decision slot")


def validate_resume_config(saved, current):
    mismatches = [key for key in RESUME_FIELDS if key not in saved or saved[key] != current.get(key)]
    if mismatches:
        raise ValueError("Resume configuration/provenance mismatch: " + ", ".join(mismatches))


def validate_progress(progress, n_train, batch_size, epochs):
    per_epoch = math.ceil(n_train / batch_size)
    epoch, cursor = progress["epoch"], progress["next_batch"]
    if not 0 <= epoch <= epochs or not 0 <= cursor < per_epoch or (epoch == epochs and cursor):
        raise ValueError("Invalid checkpoint epoch/batch cursor")
    if progress["update"] != epoch * per_epoch + cursor:
        raise ValueError("Checkpoint update and epoch/batch cursor disagree")
    if progress["questions_seen"] != epoch * n_train + min(cursor * batch_size, n_train):
        raise ValueError("Checkpoint questions_seen is inconsistent with exact epoch coverage")


def capture_rng():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])


def lr_factor(completed, warmup, total):
    if warmup and completed < warmup:
        return completed / warmup
    progress = min(1.0, max(0.0, (completed - warmup) / max(1, total - warmup)))
    return 0.5 * (1 + math.cos(math.pi * progress))


def native_slot_logits(self, input_ids, attention_mask, slot_idx, slot_batch, nopts):
    """Unwrap PEFT's wrapper, retaining its adapted layers inside the causal backbone."""
    from decider.prompt import MAX_OPTIONS
    base = self.lm.get_base_model() if hasattr(self.lm, "get_base_model") else self.lm
    hidden = base.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
    selected = hidden[slot_batch, slot_idx]
    letters = base.lm_head.weight[self.letters]
    logits = torch.nn.functional.linear(selected, letters).float()
    return logits.masked_fill(torch.arange(MAX_OPTIONS, device=logits.device)[None, :] >= nopts[:, None], float("-inf"))


def attach_lora(model, adapter_path=None):
    from peft import LoraConfig, PeftModel, get_peft_model
    model.lm.requires_grad_(False)
    if adapter_path:
        model.lm = PeftModel.from_pretrained(model.lm, adapter_path, is_trainable=True)
    else:
        config = LoraConfig(r=16, lora_alpha=32, lora_dropout=.05, target_modules=list(LORA_TARGETS),
                            bias="none", task_type="CAUSAL_LM")
        model.lm = get_peft_model(model.lm, config)
    model.slot_logits = types.MethodType(native_slot_logits, model)
    trainable = [name for name, param in model.named_parameters() if param.requires_grad]
    if not trainable or any(".lora_A." not in name and ".lora_B." not in name for name in trainable):
        raise RuntimeError("Only LoRA A/B parameters may be trainable")
    base = model.lm.get_base_model()
    if base.get_input_embeddings().weight.requires_grad or base.get_output_embeddings().weight.requires_grad:
        raise RuntimeError("Released embedding and tied LM head must stay frozen")
    return model


def load_decision_model(path, adapter_path=None):
    """Keep upstream forward/collate semantics and fail on incomplete HF weight loading."""
    from decider.model import DecisionModel
    from decider.prompt import letter_ids
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    # Construct the upstream module without its unchecked from_pretrained call.
    model = DecisionModel.__new__(DecisionModel)
    torch.nn.Module.__init__(model)
    model.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model.lm, info = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, local_files_only=True, output_loading_info=True,
    )
    info = json_safe(info)
    errors = {key: info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs") if info.get(key)}
    if errors:
        raise RuntimeError("Incomplete model weight loading: " + json.dumps(errors, default=str))
    model.register_buffer("letters", torch.tensor(letter_ids(model.tok)), persistent=False)
    model.lm.config.use_cache = False
    model.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if getattr(model.lm.config, "tie_word_embeddings", False):
        if model.lm.get_input_embeddings().weight.data_ptr() != model.lm.get_output_embeddings().weight.data_ptr():
            raise RuntimeError("Expected tied input/output embeddings")
    if model.tok.pad_token_id is None:
        if model.tok.eos_token_id is None:
            raise ValueError("Tokenizer has neither padding nor EOS token")
        model.tok.pad_token = model.tok.eos_token
    attach_lora(model, adapter_path)
    return model, info


def summarize_predictions(records):
    """Raw T=1 scores only; no priors fitted on the balanced mixture or validation."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    kept = [r for r in records if r.get("domain") != "mmlu" and r["action"] != "mmlu_answer"]
    if not kept:
        raise ValueError("No KuaiSAR validation questions")
    groups = defaultdict(list)
    for record in kept:
        groups[record["action"]].append(record)
    actions, correct, total_tp, total_fp, total_fn = {}, 0, 0, 0, 0
    binary_n = 0
    for action, rows in groups.items():
        y = np.asarray([r["label"] for r in rows], dtype=int)
        p = np.asarray([r["probabilities"] for r in rows], dtype=float)
        if not np.isfinite(p).all() or not np.allclose(p.sum(axis=1), 1, atol=1e-5):
            raise ValueError("Nonfinite or unnormalized validation probabilities")
        n = len(y)
        result = {"n": n, "log_loss": float(np.mean([r["nll"] for r in rows]))}
        if p.shape[1] == 2:
            score = p[:, 1]
            predicted = score >= .5
            tp = int(((y == 1) & predicted).sum()); fp = int(((y == 0) & predicted).sum())
            fn = int(((y == 1) & ~predicted).sum()); tn = int(((y == 0) & ~predicted).sum())
            total_tp += tp; total_fp += fp; total_fn += fn; binary_n += n
            both = bool((y == 1).any() and (y == 0).any())
            bins = np.minimum((score * 15).astype(int), 14)
            ece = sum(float((bins == b).mean()) * abs(float(score[bins == b].mean() - y[bins == b].mean()))
                      for b in range(15) if (bins == b).any())
            result.update(positives=int(y.sum()), negatives=int((y == 0).sum()), prevalence=float(y.mean()),
                          mean_probability=float(score.mean()), accuracy_at_05=(tp + tn) / n,
                          precision_at_05=tp / (tp + fp) if tp + fp else None,
                          recall_at_05=tp / (tp + fn) if tp + fn else None,
                          f1_at_05=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
                          confusion_at_05={"tp": tp, "fp": fp, "fn": fn, "tn": tn},
                          roc_auc=float(roc_auc_score(y, score)) if both else None,
                          average_precision=float(average_precision_score(y, score)) if both else None,
                          brier=float(np.mean((score - y) ** 2)), ece_15=ece)
            correct += tp + tn
        else:
            predicted = p.argmax(axis=1)
            matrix = np.zeros((p.shape[1], p.shape[1]), dtype=int)
            np.add.at(matrix, (y, predicted), 1)
            observed = sorted(set(y.tolist()) | set(predicted.tolist()))
            f1s = [2 * matrix[k, k] / (matrix[k].sum() + matrix[:, k].sum()) for k in observed]
            gold = np.eye(p.shape[1])[y]
            result.update(accuracy=float((predicted == y).mean()), macro_f1_observed_classes=float(np.mean(f1s)),
                          bin_counts=np.bincount(y, minlength=p.shape[1]).tolist(), confusion_matrix=matrix.tolist(),
                          multiclass_brier=float(((p - gold) ** 2).sum(axis=1).mean()),
                          rps=float(((p.cumsum(axis=1)[:, :-1] - gold.cumsum(axis=1)[:, :-1]) ** 2).mean()))
            correct += int((predicted == y).sum())
        actions[action] = result
    denominator = 2 * total_tp + total_fp + total_fn
    return {
        "actions": actions, "n_questions": len(kept), "nll": float(np.mean([r["nll"] for r in kept])),
        "classification_summary": {"n_questions": len(kept), "correct_questions": correct,
                                   "accuracy": correct / len(kept), "binary_n_questions": binary_n,
                                   "binary_positive_micro_f1_at_05": 2 * total_tp / denominator if denominator else None},
        "prediction_stage": "uncalibrated", "temperature": 1.0,
        "protocol": {"decision_threshold": .5, "threshold_tuned": False, "ordinal_decision": "argmax",
                     "nll_definition": "mean raw native class log-softmax NLL, question weighted, no clipping",
                     "population_prior_correction": False, "mmlu": "training-only; excluded from validation metrics"},
    }


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n"); handle.flush(); os.fsync(handle.fileno())
    os.replace(temp, path)


def write_training_state(directory, optimizer, scheduler, progress, config, rng_by_rank):
    """Commit both trainer state and human-readable progress through one atomic link."""
    directory = Path(directory)
    versions = directory / "training_state_versions"
    versions.mkdir(exist_ok=True)
    revision = versions / f"state_{time.time_ns()}_{os.getpid()}"
    revision.mkdir()
    torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "progress": progress, "config": config, "rng_by_rank": rng_by_rank}, revision / "trainer_state.pt")
    atomic_json(revision / "progress.json", progress)
    temporary = directory / (".training_state." + revision.name + ".tmp")
    temporary.symlink_to(revision.relative_to(directory), target_is_directory=True)
    os.replace(temporary, directory / "training_state")
    # These stable paths also work for tools that read the original checkpoint layout.
    for name in ("trainer_state.pt", "progress.json"):
        path = directory / name
        if not path.is_symlink():
            link = directory / ("." + name + "." + revision.name + ".tmp")
            link.symlink_to(Path("training_state") / name)
            os.replace(link, path)
    # Keep the previous metadata revision for recovery/inspection; adapters are unchanged.
    for obsolete in sorted(versions.iterdir())[:-2]:
        shutil.rmtree(obsolete)


def save_checkpoint(model, optimizer, scheduler, progress, config, rng_by_rank, directory, base_model):
    """Rank zero only, after all ranks captured RNG at a completed update boundary."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    name = f"step_{progress['update']:08d}"
    final = directory / name
    if final.exists():
        if (final / "COMPLETE").exists():
            write_training_state(final, optimizer, scheduler, progress, config, rng_by_rank)
            return final
        raise RuntimeError(f"Incomplete checkpoint already exists: {final}")
    temporary = directory / (name + f".tmp.{os.getpid()}")
    temporary.mkdir()
    model.lm.save_pretrained(temporary, safe_serialization=True, save_embedding_layers=False)
    model.tok.save_pretrained(temporary)
    source_config = Path(base_model) / "decider_config.json"
    decider_config = json.loads(source_config.read_text()) if source_config.exists() else {}
    decider_config.update(temperature=1.0, temperature_schema_first=1.0, isolated_levels=False,
                          adapted=True, adaptation="KuaiSAR balanced questions + training-only MMLU, LoRA CE fine-tune",
                          base_model_local=str(Path(base_model).resolve()), base_model_identity=config["model_identity"])
    atomic_json(temporary / "decider_config.json", decider_config)
    atomic_json(temporary / "run_config.json", config)
    write_training_state(temporary, optimizer, scheduler, progress, config, rng_by_rank)
    (temporary / "COMPLETE").write_text("complete\n")
    os.replace(temporary, final)
    return final


def prune_checkpoints(directory, keep_last, best_step=None):
    """Retain recent resumable states, the current best, and every epoch endpoint."""
    directory = Path(directory)
    entries = []
    for path in directory.glob("step_*"):
        if not (path / "COMPLETE").exists():
            continue
        progress = json.loads((path / "progress.json").read_text())
        entries.append((progress["update"], path, progress))
    entries.sort()
    recent = {path for _, path, _ in entries[-max(1, keep_last):]}
    removed = []
    for update, path, progress in entries:
        if path not in recent and update != best_step and not progress.get("epoch_endpoint"):
            shutil.rmtree(path)
            removed.append(str(path))
    return removed


def prepare_resume_markers(directory):
    directory = Path(directory)
    if StopRequest(directory / "control.json").requested():
        raise ValueError("Resume blocked: control.json still requests stop; explicitly clear that request before resuming")
    for name in ("STOPPED.json", "FINISHED.json"):
        (directory / name).unlink(missing_ok=True)
    for marker in directory.glob("FAILED_rank*.json"):
        marker.unlink()


def audit_adapter_gradients(model):
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    frozen = [(name, p) for name, p in model.named_parameters() if not p.requires_grad]
    nonzero = sum(p.grad is not None and bool(torch.count_nonzero(p.grad).item()) for _, p in trainable)
    frozen_with_grad = [name for name, p in frozen if p.grad is not None]
    if not nonzero or frozen_with_grad:
        raise RuntimeError(f"Invalid adapter gradients: nonzero tensors={nonzero}; frozen tensors with gradients={frozen_with_grad}")
    return {"trainable_parameters": sum(p.numel() for _, p in trainable),
            "frozen_parameters": sum(p.numel() for _, p in frozen), "trainable_tensors": len(trainable),
            "gradient_tensors": sum(p.grad is not None for _, p in trainable),
            "nonzero_gradient_tensors": nonzero, "frozen_gradient_tensors": len(frozen_with_grad)}


class StopRequest:
    def __init__(self, path):
        self.path = Path(path)
        self.signalled = False

    def signal(self, signum, frame):
        self.signalled = True

    def requested(self):
        if self.signalled:
            return True
        try:
            value = json.loads(self.path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return False
        return value.get("stop") is True or value.get("action") in ("stop", "save_and_stop")
