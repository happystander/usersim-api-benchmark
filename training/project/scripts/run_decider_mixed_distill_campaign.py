#!/usr/bin/env python3
"""Own one mixed-data experiment; never interrupt earlier GPU work.

The template is intentionally not runnable until teacher/data audits are sealed.
The trainer releases its four GPUs at each 0.2-epoch checkpoint. This controller
evaluates that exact checkpoint on the frozen hist50 cohort, audits the saved
predictions, and only then writes the acknowledgement allowing training to resume.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack
from datetime import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "runs/decider_mixed_hist20_distill_20261001"
QWEN_GATE = ROOT / "runs/qwen_hist50_ood_tp2_recovery_20261001"
OOD = ROOT / "data/processed/decider_rating_ood_hist50_capped10k_8k_v1"
OOD_SHA = "80817a949031ed7c416e365190d8810fe5667fd6045fbd2b3a4a6e88ff0563e8"
DEVICES = (0, 3, 6, 7)
N_OOD = 16495
N_CHECKPOINTS = 20
BASE_DIRECTORY = ROOT / "runs/decider_stage2_step2000_hist50_ood_20260929/base"
BASE_AUDIT = ROOT / "results/decider_hist50_final_independent_audit.json"
STOP_REQUESTED = False


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with tmp.open("w") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n"); handle.flush(); os.fsync(handle.fileno())
    tmp.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def template():
    return {
        "schema_version": 1, "experiment": "decider_mixed_hist20_distill_v1",
        "out": str(DEFAULT_OUT), "previous_qwen_campaign": str(QWEN_GATE),
        "base_model": str(ROOT / "data/models/decider_2b_v8"),
        "model_lock": str(ROOT / "configs/decider_model_lock.json"),
        "initial_adapter": None, "adaptation": "lora",
        "teacher_model_id": "Qwen/Qwen3.5-9B",
        "teacher_ood_directory": None, "teacher_ood_audit": None,
        "teacher_probabilities": None, "teacher_manifest": None,
        "data_directory": None, "rows_file": None, "readiness_audit": None,
        "dataset_policy": {"kuaisar": 100000, "movielens": 100000,
            "mmlu_splits": ["dev", "validation", "auxiliary_train", "test"],
            "mmlu_test_is_independent_evaluation": False,
            "minimum_visible_history": 20, "max_native_tokens": 10000,
            "balance": "equal option counts within each task; replenish deficient classes",
            "soft_fraction": 0.30, "hard_fraction": 0.70,
            "phase_split": "deterministic, stratified by domain/task/option; disjoint IDs"},
        "schedule": [{"name": "soft", "epochs": 2, "loss": "weighted_gt_ce_and_teacher_kl",
                      "distill_gt_weight": 0.3, "distill_teacher_weight": 0.7},
                     {"name": "hard", "epochs": 2, "loss": "gold_cross_entropy"}],
        "save_every_epoch_fraction": 0.2, "scheduled_checkpoints": N_CHECKPOINTS,
        "ood_cache": str(OOD), "ood_manifest_sha256": OOD_SHA,
        "base_zero_shot_directory": str(BASE_DIRECTORY), "base_zero_shot_prior_audit": str(BASE_AUDIT),
        "ood_per_checkpoint": N_OOD, "ood_checkpoints": "all scheduled checkpoints",
        "physical_gpus": list(DEVICES),
        "training": {"global_batch": 32, "max_length": 10000, "lr": 1e-5,
            "temperature": 1.0, "warmup": 150, "micro_max_rows": 8,
            "micro_max_tokens": 80384, "distill_gt_weight": 0.3, "distill_teacher_weight": 0.7},
        "evaluation": {"micro_max_rows": 128, "micro_max_tokens": 131072},
        "cleanup": {"preserve_all_scheduled_checkpoints": True,
            "preserve_all_predictions_and_reports": True,
            "delete_historical_runs": False,
            "policy": "only own unreferenced temporary artifacts after successful atomic commits; no automatic recursive deletion"},
        "evaluator": str(ROOT / "scripts/evaluate_decider_rating_ood.py"),
        "trainer": str(ROOT / "scripts/train_decider_mixed_distill.py"),
    }


def validate_config(config):
    reference = template()
    for key in ("schema_version", "experiment", "initial_adapter", "adaptation", "teacher_model_id",
                "dataset_policy", "schedule", "save_every_epoch_fraction", "scheduled_checkpoints",
                "ood_manifest_sha256", "ood_per_checkpoint", "ood_checkpoints", "physical_gpus", "cleanup"):
        require(config.get(key) == reference[key], f"Authorized experiment setting changed: {key}")
    for key in ("base_model", "model_lock", "previous_qwen_campaign", "ood_cache", "trainer", "evaluator",
                "base_zero_shot_directory", "base_zero_shot_prior_audit"):
        require(Path(config[key]).resolve() == Path(reference[key]).resolve(), f"Unexpected {key}")
    out = Path(config["out"]).resolve()
    require(out.parent == ROOT / "runs" and out != QWEN_GATE and out.name.startswith("decider_mixed_hist20_distill"),
            "Campaign must own a new named runs/decider_mixed_hist20_distill directory")
    require(config["training"]["global_batch"] == 32 and config["training"]["max_length"] == 10000,
            "Expected global batch 32 and maximum native length 10000")
    require(config["training"].get("distill_gt_weight") == 0.3
            and config["training"].get("distill_teacher_weight") == 0.7,
            "Soft phase must use 0.3 gold CE + 0.7 teacher-to-student KL")
    for group, names in (("training", ("lr", "temperature", "warmup", "micro_max_rows", "micro_max_tokens")),
                         ("evaluation", ("micro_max_rows", "micro_max_tokens"))):
        require(all(isinstance(config[group][key], (int, float)) and config[group][key] > 0 for key in names),
                "Positive training/evaluation controls required")
    require(config["training"]["micro_max_tokens"] >= 10048, "A padded longest input must fit")
    return out


def required_paths(config):
    """Absolute immutable files the outer guardian must bind in its launch audit."""
    required = [Path(config[name]) for name in ("teacher_ood_audit", "teacher_probabilities", "teacher_manifest",
                "rows_file", "readiness_audit", "model_lock", "trainer", "evaluator")]
    required += [Path(config["data_directory"]) / name for name in ("manifest.json", "COMPLETE")]
    required += [Path(config["teacher_manifest"]).parent / "COMPLETE"]
    required += [Path(config["teacher_ood_directory"]) / "COMPLETE", Path(config["ood_cache"]) / "manifest.json",
                 ROOT / "src/decider_usersim/mixed_distill.py", Path(__file__).resolve(), BASE_AUDIT,
                 ROOT / "scripts/append_mixed_experiment_report.py"]
    required += [BASE_DIRECTORY / name for name in ("COMPLETE", "run_config.json", "predictions.jsonl", "metrics.json")]
    required += [ROOT / name for name in ("src/decider_usersim/runtime.py", "src/decider_usersim/data.py",
                 "vendor/decider/decider/model.py", "vendor/decider/decider/prompt.py", "scripts/evaluate_decider_benchmarks.py")]
    return sorted(set(path.resolve() for path in required))


def readiness(config, config_path):
    """A prepared template cannot become a launch by merely adding file names."""
    validate_config(config)
    names = ("teacher_ood_directory", "teacher_ood_audit", "teacher_probabilities", "teacher_manifest",
             "data_directory", "rows_file", "readiness_audit")
    missing = [name for name in names if not config.get(name)]
    if missing:
        return False, {"missing": missing, "reason": "Teacher/data preparation and independent launch audit are required"}
    required = required_paths(config)
    absent = [str(path) for path in required if not path.is_file()]
    if absent:
        return False, {"missing_files": absent, "reason": "Required sealed input has not been produced"}
    proof = read(config["readiness_audit"])
    require(proof.get("status") == "PASS" and proof.get("campaign_config_sha256") == sha(config_path),
            "Readiness audit does not bind this exact final campaign configuration")
    frozen = proof.get("frozen_files_sha256", {})
    for path in required:
        if path == Path(config["readiness_audit"]):
            continue
        require(str(path.resolve()) in frozen and sha(path) == frozen[str(path.resolve())],
                "Required input/code missing or changed in launch audit: " + str(path))
    for name, digest in frozen.items():
        require(sha(name) == digest, "Frozen experiment input changed: " + name)
    require(sha(Path(config["ood_cache"]) / "manifest.json") == OOD_SHA, "Frozen hist50 cohort changed")
    teacher_audit = read(config["teacher_ood_audit"])
    require(teacher_audit.get("status") == "PASS" and teacher_audit.get("n_questions") == N_OOD,
            "Teacher must first finish and pass the complete same-cohort OOD audit")
    require(teacher_audit.get("model_id") == config["teacher_model_id"]
            and teacher_audit.get("cache_manifest_sha256") == OOD_SHA,
            "Teacher baseline used a different teacher/cohort")
    return True, {"readiness_audit_sha256": sha(config["readiness_audit"]), "frozen_files": len(frozen)}


def previous_qwen_complete(directory):
    """A weights-loaded, evaluation-complete, or report-only state is insufficient."""
    directory = Path(directory)
    status = read(directory / "status.json") if (directory / "status.json").is_file() else {}
    if status.get("state") != "complete":
        return False, {"reason": "waiting_for_existing_qwen_evaluation_reports_and_append", "previous_status": status}
    for name in ("COMPLETE", "report.md", "comparison.json", "paired_audit.json",
                 "exp_res_append_audit.json", "exp_res_append_plan.json"):
        require((directory / name).is_file(), "Completed Qwen campaign is missing " + name)
    marker = read(directory / "COMPLETE")
    require(marker.get("models") == ["qwen25_7b_instruct", "qwen3_8b_base"]
            and marker.get("n_questions_per_model") == N_OOD, "Unexpected prior Qwen evaluation coverage")
    require(marker.get("report_sha256") == sha(directory / "report.md")
            and marker.get("comparison_sha256") == sha(directory / "comparison.json"), "Prior Qwen result seal changed")
    audit = read(directory / "paired_audit.json")
    require(audit.get("status") == "PASS" and read(directory / "comparison.json").get("audit") == audit,
            "Prior Qwen paired audit did not pass")
    append = read(directory / "exp_res_append_audit.json")
    plan = read(directory / "exp_res_append_plan.json")
    require(append.get("status") == "PASS" and append.get("prior_document_preserved_as_exact_prefix") is True,
            "Prior Qwen canonical report append did not pass")
    canonical = Path(append["output"]).read_bytes()
    start = plan["prior_output_bytes"]
    planned_append = (directory / "exp_res_appendix.md").read_bytes()
    require(hashlib.sha256(planned_append).hexdigest() == plan["append_sha256"]
            and canonical[start:start + len(planned_append)] == planned_append,
            "Prior Qwen canonical report appendix is absent or changed")
    return True, {"campaign": str(directory), "complete_sha256": sha(directory / "COMPLETE"),
                  "append_audit_sha256": sha(directory / "exp_res_append_audit.json")}


def pearson(xs, ys):
    n = len(xs)
    require(n == len(ys) and n > 0, "Correlation requires paired nonempty values")
    ax, ay = math.fsum(xs) / n, math.fsum(ys) / n
    dx, dy = [x - ax for x in xs], [y - ay for y in ys]
    denom = math.sqrt(math.fsum(x*x for x in dx) * math.fsum(y*y for y in dy))
    return math.fsum(x*y for x, y in zip(dx, dy)) / denom if denom else None


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    first = 0
    while first < len(order):
        end = first + 1
        while end < len(order) and values[order[end]] == values[order[first]]:
            end += 1
        average = (first + 1 + end) / 2
        for i in order[first:end]:
            result[i] = average
        first = end
    return result


def correlate(rows):
    gold = [row["gold_rating"] for row in rows]
    hard = [row["predicted_rating"] for row in rows]
    expected = [row["expected_rating"] for row in rows]
    return {"hard_pearson": pearson(gold, hard), "expected_pearson": pearson(gold, expected),
            "hard_spearman": pearson(ranks(gold), ranks(hard)),
            "expected_spearman": pearson(ranks(gold), ranks(expected))}


def audit_evaluation(directory, cache, checkpoint, *, destination=None):
    """Verify all saved identities and probabilities before acknowledging OOD."""
    from evaluate_decider_rating_ood import rating_metrics, rating_text, validate_rating_prediction
    from evaluate_decider_benchmarks import json_hash
    directory, cache = map(Path, (directory, cache))
    checkpoint = Path(checkpoint) if checkpoint is not None else None
    marker = read(directory / "COMPLETE")
    require(marker["n_questions"] == N_OOD, "OOD suite did not cover all fixed samples")
    for name, digest in marker["files_sha256"].items():
        require(sha(directory / name) == digest, "OOD result file seal changed")
    config = read(directory / "run_config.json")
    require(json_hash(config) == marker["config_sha256"], "OOD config seal changed")
    require(config["cache_manifest_sha256"] == OOD_SHA and Path(config["cache"]).resolve() == cache.resolve(),
            "OOD evaluation used another cohort")
    if checkpoint is None:
        require(config["adapter"] is None and directory.resolve() == BASE_DIRECTORY,
                "Only the frozen released-v8 result may be reused as zero-shot")
        base_proof = read(BASE_AUDIT)
        require(base_proof.get("status") == "PASS" and base_proof.get("samples_per_model") == N_OOD
                and base_proof.get("cache_manifest_sha256") == OOD_SHA,
                "Original Decider baseline independent audit no longer matches the fixed cohort")
        require(destination is not None, "A baseline audit must be written only inside the new campaign")
    else:
        require(Path(config["adapter"]["path"]).resolve() == checkpoint.resolve(), "OOD adapter differs from requested checkpoint")
        for name, digest in config["adapter"]["files_sha256"].items():
            require(sha(checkpoint / name) == digest, "Evaluated checkpoint file changed")
    require(Path(config["base"]["path"]).resolve() == ROOT / "data/models/decider_2b_v8"
            and config["base"]["model_lock_sha256"] == sha(ROOT / "configs/decider_model_lock.json"),
            "OOD baseline or checkpoint used a different released model")
    groups = defaultdict(list)
    with (cache / "records.jsonl").open() as source, (directory / "predictions.jsonl").open() as predicted:
        for index, line in enumerate(source):
            expected = json.loads(line)
            expected["options"] = [rating_text(v) for v in expected["rating_values"]]
            row_line = predicted.readline()
            require(bool(row_line), "OOD prediction list ended before the frozen cohort")
            row = json.loads(row_line)
            require(expected["index"] == row["index"] == index, "OOD sample order changed")
            validate_rating_prediction(row, expected)
            groups[row["domain"]].append(row)
        require(not predicted.readline(), "OOD prediction list has extra records")
    require(sum(map(len, groups.values())) == N_OOD, "OOD audit coverage mismatch")
    metrics = read(directory / "metrics.json")
    summary = {}
    for name, rows in groups.items():
        result = rating_metrics(rows, rows[0]["rating_values"])
        for key in ("accuracy", "macro_f1", "nll", "mae"):
            require(math.isclose(result[key], metrics["domains"][name][key], rel_tol=1e-10, abs_tol=1e-10),
                    "OOD recomputed metric mismatch: " + name + "/" + key)
        summary[name] = {**result, **correlate(rows)}
    result = {"status": "PASS", "n_questions": N_OOD, "checkpoint": str(checkpoint.resolve()) if checkpoint else None,
              "checkpoint_progress_sha256": sha(checkpoint / "progress.json") if checkpoint else None,
              "cache_manifest_sha256": OOD_SHA, "completed_at": now(), "domains": summary,
              "prediction_sha256": sha(directory / "predictions.jsonl"),
              "metrics_sha256": sha(directory / "metrics.json"),
              "evaluation_complete_sha256": sha(directory / "COMPLETE")}
    target = Path(destination) if destination else directory / "independent_audit.json"
    if target.exists():
        previous = read(target)
        require({k: v for k, v in previous.items() if k != "completed_at"}
                == {k: v for k, v in result.items() if k != "completed_at"}, "Existing OOD audit changed")
        return target
    atomic(target, result)
    return target


def training_command(config, resume):
    train = config["training"]
    command = [str(ROOT / ".venv-decider/bin/torchrun"), "--standalone", "--nproc_per_node=4", config["trainer"],
               "--model", config["base_model"], "--model-lock", config["model_lock"],
               "--data", config["data_directory"], "--rows", config["rows_file"],
               "--teacher-probabilities", config["teacher_probabilities"], "--teacher-manifest", config["teacher_manifest"],
               "--ood-manifest", str(Path(config["ood_cache"]) / "manifest.json"),
               "--out", str(Path(config["out"]) / "training")]
    for key, value in train.items():
        command.extend(["--" + key.replace("_", "-"), str(value)])
    if resume:
        command.extend(["--resume", "latest"])
    return command


def evaluation_command(config, checkpoint, destination):
    command = [str(ROOT / ".venv-decider/bin/torchrun"), "--standalone", "--nproc_per_node=4", config["evaluator"],
               "evaluate", "--model", config["base_model"], "--model-lock", config["model_lock"],
               "--cache", config["ood_cache"], "--adapter", str(checkpoint), "--out", str(destination)]
    for key, value in config["evaluation"].items():
        command.extend(["--" + key.replace("_", "-"), str(value)])
    if (destination / "run_config.json").exists():
        command.append("--resume")
    return command


def environment():
    return dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(map(str, DEVICES)), OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                PYTHONPATH=str(ROOT / "src") + ":" + str(ROOT / "vendor/decider"))


def set_status(out, state, **values):
    atomic(out / "status.json", {"state": state, "pid": os.getpid(), "updated_at": now(), **values})


def stopped(out):
    return STOP_REQUESTED or (out / "STOP").exists()


def launch(out, stage, command):
    """Signal only the child session created here, never unrelated GPU processes."""
    with (out / (stage + ".log")).open("ab", buffering=0) as log:
        process = subprocess.Popen(command, cwd=ROOT, env=environment(), stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        atomic(out / (stage + "_launch.json"), {"pid": process.pid, "argv": command, "started_at": now()})
        stopping = False
        while process.poll() is None:
            if stopped(out) and not stopping:
                os.killpg(process.pid, signal.SIGTERM)
                stopping = True
            set_status(out, stage + ("_stopping" if stopping else ""), child_pid=process.pid)
            time.sleep(10)
        if stopping:
            raise InterruptedError("Own campaign stopped; trainer/evaluator state retained")
        require(process.returncode == 0, f"{stage} failed ({process.returncode}); see {stage}.log")


def validate_ood_request(request, train, config):
    require(request.get("stage") == "kuaisar_movielens_mmlu_soft30_hard70_v1"
            and request.get("status") == "pending", "Unknown OOD request stage/status")
    checkpoint = Path(request["checkpoint"]).resolve()
    require(checkpoint.parent == train / "checkpoints" and checkpoint.name.startswith("step_"),
            "OOD request checkpoint is not owned by this new training run")
    require((checkpoint / "COMPLETE").is_file(), "Requested training checkpoint is incomplete")
    require(request["checkpoint_progress_sha256"] == sha(checkpoint / "progress.json"),
            "Requested checkpoint progress changed")
    require(request["checkpoint_adapter_sha256"] == sha(checkpoint / "adapter_model.safetensors"),
            "Requested checkpoint adapter changed")
    require(request["ood_manifest_sha256"] == config["ood_manifest_sha256"], "Requested OOD cohort changed")
    return checkpoint


def pending_request(train, config):
    pending = read(train / "NEEDS_OOD.json")
    require(pending.get("status") == "needs_ood", "Unknown trainer boundary status")
    path = Path(pending["request_path"]).resolve()
    require(path.parent == train / "ood_requests" and path.is_file(), "Unowned or missing trainer OOD request")
    request = read(path)
    checkpoint = validate_ood_request(request, train, config)
    require(Path(pending["checkpoint"]).resolve() == checkpoint and path.stem == checkpoint.name,
            "Pending marker and immutable OOD request disagree")
    return request, checkpoint


def refresh_report(out):
    records = []
    for path in sorted((out / "ood").glob("step_*/independent_audit.json")):
        audit = read(path)
        require(audit["status"] == "PASS", "Unpassed OOD audit encountered")
        progress = read(Path(audit["checkpoint"]) / "progress.json")
        records.append({"checkpoint": Path(audit["checkpoint"]).name, "progress": progress,
                        "audit": str(path), "audit_sha256": sha(path), "domains": audit["domains"]})
    lines = ["# Mixed KuaiSAR + MovieLens + all MMLU distillation", "",
             "Original non-RL Decider 2B v8 + fresh LoRA; soft 30% for two epochs using 0.3 gold CE + 0.7 KL(teacher || student), then hard 70% for two epochs using gold CE. Temperature is 1.", "",
             "Each scheduled checkpoint uses the same 16,495 hist50 OOD samples; MMLU test is training data and is not an independent test.", "",
             "| Checkpoint | Domain | N | Accuracy | Macro-F1 | Hard Pearson | Expected Pearson | Hard Spearman | Expected Spearman |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    def number(value):
        return "undefined" if value is None else f"{value:.6f}"
    baseline = read(out / "base_zero_shot_reuse_audit.json") if (out / "base_zero_shot_reuse_audit.json").is_file() else None
    displayed = ([{"checkpoint": "original_v8_zero_shot_reused", "domains": baseline["domains"]}] if baseline else []) + records
    for record in displayed:
        for domain, metrics in record["domains"].items():
            lines.append("| " + " | ".join([record["checkpoint"], domain, str(metrics["n_questions"]),
                f"{100*metrics['accuracy']:.2f}%", f"{100*metrics['macro_f1']:.2f}%",
                *[number(metrics[key]) for key in ("hard_pearson", "expected_pearson", "hard_spearman", "expected_spearman")]]) + " |")
    for record in displayed:
        lines.extend(["", "## " + record["checkpoint"], "", "| Domain | Rating | Support | Predicted | Precision | Recall | F1 |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for domain, metrics in record["domains"].items():
            for row in metrics["per_class"]:
                lines.append("| " + " | ".join([domain, str(row["rating"]), str(row["support"]), str(row["predicted_count"]),
                    *[f"{100*row[key]:.2f}%" for key in ("precision", "recall", "f1")]]) + " |")
    report = out / "report.md"
    tmp = out / ("report.md.tmp." + str(os.getpid()))
    tmp.write_text("\n".join(lines) + "\n"); tmp.replace(report)
    atomic(out / "comparison.json", {"n_completed_checkpoints": len(records), "records": records,
           "base_zero_shot": baseline,
           "ood_samples_per_checkpoint": N_OOD, "requested_checkpoints": N_CHECKPOINTS,
           "report_sha256": sha(report)})
    return records


def append_checkpoint_report(out, checkpoint, audit_path):
    """Persist every completed checkpoint in the user's canonical Markdown."""
    from append_mixed_experiment_report import append_immutable_report
    audit = read(audit_path)
    baseline = read(out / "base_zero_shot_reuse_audit.json")
    progress = read(checkpoint / "progress.json")
    lines = [f"# Mixed experiment {checkpoint.name}", "",
             f"Phase: {progress['phase']}; global update: {progress['update']}; phase update: {progress['phase_update']}.", "",
             "原始未 RL Decider 2B v8 + LoRA；相同的 16,495 条长历史三域样本。整数评分和概率期望评分分别计算相关系数。", "",
             "前 30% 数据训练 2 epoch：0.3 × GT 交叉熵 + 0.7 × KL(教师 || 学生)，T=1；后 70% 数据训练 2 epoch：GT 交叉熵。", "",
             "| Model | Domain | Accuracy | Macro-F1 | Hard Pearson | Expected Pearson | Hard Spearman | Expected Spearman |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    def fmt(value):
        return "undefined" if value is None else f"{value:.6f}"
    for label, result in (("v8 zero-shot (reused)", baseline), (checkpoint.name, audit)):
        for domain, metrics in result["domains"].items():
            lines.append("| " + " | ".join([label, domain, f"{100*metrics['accuracy']:.2f}%", f"{100*metrics['macro_f1']:.2f}%",
                *[fmt(metrics[key]) for key in ("hard_pearson", "expected_pearson", "hard_spearman", "expected_spearman")]]) + " |")
    lines.extend(["", "| Domain | Rating | Support | Predicted | Precision | Recall | F1 |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for domain, metrics in audit["domains"].items():
        for row in metrics["per_class"]:
            lines.append("| " + " | ".join([domain, str(row["rating"]), str(row["support"]), str(row["predicted_count"]),
                *[f"{100*row[key]:.2f}%" for key in ("precision", "recall", "f1")]]) + " |")
    lines.extend(["", "MMLU 的官方 test 已加入本次训练，不能作为本实验的独立测评结果。", ""])
    source = audit_path.parent / "report.md"
    content = "\n".join(lines)
    if source.exists():
        require(source.read_text() == content, "Completed checkpoint report changed")
    else:
        temporary = source.with_name(source.name + f".tmp.{os.getpid()}")
        with temporary.open("w") as handle:
            handle.write(content); handle.flush(); os.fsync(handle.fileno())
        temporary.replace(source)
    evidence_paths = [audit_path, audit_path.parent / "COMPLETE", checkpoint / "COMPLETE",
                      checkpoint / "progress.json", out / "base_zero_shot_reuse_audit.json"]
    return append_immutable_report(source, "mixed-hist20-20261001-" + checkpoint.name,
        f"混合数据蒸馏：{checkpoint.name} 三域评测", {str(path): sha(path) for path in evidence_paths},
        out / "append_transactions" / checkpoint.name)


def validate_finished(train, records):
    finished, config = read(train / "FINISHED.json"), read(train / "run_config.json")
    require(finished.get("status") == "finished"
            and finished.get("reason") == "soft2_hard2_epochs_and_20_ood_complete", "Unexpected finished-training marker")
    plan = config["phase_plan"]
    expected = {(phase, update) for phase in ("soft", "hard") for update in plan[phase]["checkpoint_phase_updates"]}
    actual = {(item["progress"]["phase"], item["progress"]["phase_update"]) for item in records}
    require(len(expected) == len(actual) == len(records) == N_CHECKPOINTS and actual == expected,
            "Completed OOD results do not cover all ten boundaries in each phase")
    progress = finished["progress"]
    require(progress["phase"] == "hard" and progress["epoch"] == 2 and progress["next_batch"] == 0
            and progress["questions_seen"] == 2 * sum(plan[phase]["n"] for phase in ("soft", "hard"))
            and progress["update"] == sum(plan[phase]["total_updates"] for phase in ("soft", "hard"))
            and progress["pending_ood"] is False, "Training did not finish the exact two plus two epochs")


def run_campaign(config, config_path):
    from run_decider_latest_rating_ood import require_free_gpus
    out = validate_config(config); out.mkdir(parents=True, exist_ok=True)
    with (out / "controller.lock").open("a") as own_lock:
        fcntl.flock(own_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ready, detail = readiness(config, config_path)
        require(ready, "Cannot start before sealed teacher/data preparation: " + json.dumps(detail))
        audit_evaluation(BASE_DIRECTORY, config["ood_cache"], None, destination=out / "base_zero_shot_reuse_audit.json")
        refresh_report(out)
        while not stopped(out):
            done, detail = previous_qwen_complete(config["previous_qwen_campaign"])
            if done:
                atomic(out / "previous_qwen_complete.json", detail)
                break
            set_status(out, "waiting_for_qwen", **detail); time.sleep(30)
        require(not stopped(out), "Campaign stopped before GPU acquisition")
        with ExitStack() as locks:
            while not stopped(out):
                temporary = ExitStack()
                try:
                    for name in ("kev_gpu0_7.lock", "decider_gpu5_6.lock"):
                        lock = temporary.enter_context((ROOT / "logs/runs" / name).open("a"))
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    snapshot = require_free_gpus(DEVICES)
                    locks.enter_context(temporary.pop_all())
                    atomic(out / "gpu_preflight.json", snapshot)
                    break
                except (BlockingIOError, RuntimeError) as error:
                    temporary.close()
                    set_status(out, "waiting_for_four_free_gpus", reason=str(error)); time.sleep(30)
            require(not stopped(out), "Campaign stopped before training")
            train = out / "training"
            while not stopped(out):
                ready, detail = readiness(config, config_path)
                require(ready, "Prepared dependency disappeared before the next stage: " + json.dumps(detail))
                if (train / "FINISHED.json").is_file():
                    records = refresh_report(out)
                    validate_finished(train, records)
                    for item in records:
                        checkpoint = Path(read(item["audit"])["checkpoint"])
                        append_checkpoint_report(out, checkpoint, Path(item["audit"]))
                    atomic(out / "COMPLETE", {"completed_at": now(), "checkpoints_evaluated": N_CHECKPOINTS,
                        "predictions": N_OOD * N_CHECKPOINTS, "training_finished_sha256": sha(train / "FINISHED.json"),
                        "report_sha256": sha(out / "report.md"), "comparison_sha256": sha(out / "comparison.json")})
                    set_status(out, "complete", report=str(out / "report.md")); return
                if (train / "NEEDS_OOD.json").is_file():
                    request, checkpoint = pending_request(train, config)
                    result = out / "ood" / checkpoint.name
                    acknowledgement = train / "ood_acknowledgements" / (checkpoint.name + ".json")
                    if not acknowledgement.exists():
                        require_free_gpus(DEVICES)
                        if not (result / "COMPLETE").is_file():
                            launch(out, "ood_" + checkpoint.name, evaluation_command(config, checkpoint, result))
                        audit = audit_evaluation(result, config["ood_cache"], checkpoint)
                        refresh_report(out)
                        append_checkpoint_report(out, checkpoint, audit)
                        atomic(acknowledgement, {"stage": request["stage"], "update": request["update"],
                            "status": "complete", "checkpoint": str(checkpoint),
                            "checkpoint_adapter_sha256": sha(checkpoint / "adapter_model.safetensors"),
                            "checkpoint_progress_sha256": sha(checkpoint / "progress.json"),
                            "ood_manifest_sha256": config["ood_manifest_sha256"],
                            "results_path": str(audit), "results_sha256": sha(audit), "completed_at": now()})
                require_free_gpus(DEVICES)
                launch(out, "training", training_command(config, (train / "run_config.json").exists()))
            raise InterruptedError("Campaign stopped between own stages")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_OUT / "training_campaign.json")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--write-template", action="store_true")
    modes.add_argument("--inspect", action="store_true", help="CPU-only dependency report; never acquire GPUs")
    modes.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.write_template:
        require(not args.config.exists(), "Refusing to overwrite an existing experiment config")
        atomic(args.config, template()); print(args.config); return
    config = read(args.config); out = validate_config(config)
    if args.inspect:
        ready, detail = readiness(config, args.config)
        done, prior = previous_qwen_complete(config["previous_qwen_campaign"])
        print(json.dumps({"status": "READY" if ready and done else "PREPARING", "launch_ready": ready and done,
              "dependencies": detail, "prior_qwen_complete": done, "prior_qwen": prior,
              "checkpoint_count": N_CHECKPOINTS, "ood_prediction_count": N_CHECKPOINTS * N_OOD,
              "historical_ood_seconds_per_checkpoint": 1902.5348509605974,
              "estimated_ood_hours_only": N_CHECKPOINTS * 1902.5348509605974 / 3600}, ensure_ascii=False, indent=2)); return
    try:
        run_campaign(config, args.config)
    except BaseException as error:
        if out.is_dir():
            set_status(out, "stopped" if isinstance(error, (KeyboardInterrupt, InterruptedError)) else "failed", error=repr(error))
        raise


if __name__ == "__main__":
    def stop_signal(*_):
        global STOP_REQUESTED
        STOP_REQUESTED = True
    signal.signal(signal.SIGTERM, stop_signal)
    signal.signal(signal.SIGINT, stop_signal)
    main()
