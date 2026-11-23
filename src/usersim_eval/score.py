"""Strict, standard-library scoring for the frozen six-domain API benchmark.

Indices are zero based. Invalid model answers remain in accuracy/F1 denominators.
Never infer probabilities from a hard answer or a model's verbal confidence.
All reported metrics are fractions (not percentages); undefined metrics are null.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence


PROBABILITY_SOURCES = frozenset({
    "native_option_logprobs", "native_logprobs", "native_probability_api",
    "normalized_option_logprobs", "native_logits",
})
NLL_FLOOR = 1e-15
PROBABILITY_TOLERANCE = 2e-5


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def rows(path: str | Path) -> Iterable[dict[str, Any]]:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            require(bool(line.strip()), f"Blank JSONL: {path.name}:{number}")
            row = json.loads(line)
            require(isinstance(row, dict), f"JSON object required: {path.name}:{number}")
            yield row


def uid(row: dict[str, Any]) -> str:
    key = row.get("row_uid", row.get("id"))
    require(isinstance(key, str) and bool(key), "Missing row_uid")
    return key


def indexed(path: str | Path, keep: Sequence[str] | None = None) -> dict[str, dict[str, Any]]:
    result = {}
    for row in rows(path):
        key = uid(row)
        require(key not in result, f"Duplicate UID in {Path(path).name}: {key}")
        result[key] = row if keep is None else {field: row[field] for field in keep if field in row}
    require(bool(result), f"Empty JSONL: {Path(path).name}")
    return result


def cohort_semantics_sha256(inputs: dict[str, dict[str, Any]], labels: dict[str, dict[str, Any]]) -> str:
    """Hash sorted UIDs, declared task/option semantics and GT (not private history).

    This permits checking a portable data export against the archived reference.
    Input-file SHA256 and the export's context audit separately pin visible history.
    """
    digest = hashlib.sha256()
    for key in sorted(inputs):
        inp, gt = inputs[key], labels[key]
        record = {"row_uid": key, "domain": inp["domain"], "task": inp["task"],
                  "options": inp["options"], "option_values": inp.get("option_values"),
                  "ordered": inp.get("ordered", False),
                  "label_index": gt.get("label_index", gt.get("answer_index")),
                  "n_options": gt.get("n_options", len(inp["options"]))}
        digest.update((json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8"))
    return digest.hexdigest()


def pearson(x: Sequence[float], y: Sequence[float]) -> float | None:
    require(len(x) == len(y), "Correlation vectors differ in length")
    if len(x) < 2:
        return None
    mx, my = math.fsum(x) / len(x), math.fsum(y) / len(y)
    dx, dy = [value - mx for value in x], [value - my for value in y]
    xx, yy = math.fsum(v * v for v in dx), math.fsum(v * v for v in dy)
    if xx == 0 or yy == 0:
        return None
    return max(-1.0, min(1.0, math.fsum(a * b for a, b in zip(dx, dy)) / math.sqrt(xx * yy)))


def ranks(values: Sequence[float]) -> list[float]:
    """Zero-based average ranks; rank origin does not change Spearman's rho."""
    order = sorted(range(len(values)), key=values.__getitem__)
    result, i = [0.0] * len(values), 0
    while i < len(values):
        j = i + 1
        while j < len(values) and values[order[j]] == values[order[i]]:
            j += 1
        for at in range(i, j):
            result[order[at]] = (i + j - 1) / 2
        i = j
    return result


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    return pearson(ranks(x), ranks(y))


def binary_auc(truth: Sequence[int], positive_scores: Sequence[float]) -> float | None:
    require(len(truth) == len(positive_scores), "AUC vectors differ in length")
    positives = sum(truth)
    negatives = len(truth) - positives
    if not positives or not negatives:
        return None
    rank = ranks(positive_scores)
    # Our ranks start at zero; the positive rank-sum minimum is p*(p-1)/2.
    return (sum(r for r, y in zip(rank, truth) if y == 1) - positives * (positives - 1) / 2) / (positives * negatives)


def choice(prediction: dict[str, Any], k: int, key: str) -> int | None:
    supplied = prediction.get("prediction_index", prediction.get("predicted_choice_index"))
    if "prediction_index" in prediction and "predicted_choice_index" in prediction:
        require(prediction["prediction_index"] == prediction["predicted_choice_index"], f"Conflicting hard choices: {key}")
    invalid = prediction.get("invalid", not prediction.get("parse_valid", supplied is not None))
    require(type(invalid) is bool, f"invalid must be boolean: {key}")
    if "parse_valid" in prediction:
        require(type(prediction["parse_valid"]) is bool and prediction["parse_valid"] == (not invalid),
                f"Conflicting parse validity: {key}")
    if invalid:
        require(supplied is None, f"Invalid row must have null choice: {key}")
        return None
    require(type(supplied) is int and 0 <= supplied < k, f"Bad zero-based choice: {key}")
    return supplied


def probability(prediction: dict[str, Any], k: int, truth: int, key: str) -> dict[str, Any] | None:
    p = prediction.get("probabilities")
    lp = prediction.get("log_probabilities")
    if p is None:
        require(lp is None, f"log_probabilities require probabilities: {key}")
        return None
    source = prediction.get("probability_source")
    require(isinstance(source, str) and source in PROBABILITY_SOURCES,
            f"Genuine probability_source required; verbal/self-reported/one-hot probabilities are not accepted: {key}")
    require(isinstance(p, list) and len(p) == k and all(
        type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1 for value in p),
        f"Invalid probability vector: {key}")
    require(abs(math.fsum(p) - 1) < PROBABILITY_TOLERANCE,
            f"Unnormalized probabilities (no silent renormalization): {key}")
    clipped = False
    if lp is not None:
        require(isinstance(lp, list) and len(lp) == k and all(
            type(value) in (int, float) and math.isfinite(value) and value <= 0 for value in lp),
            f"Invalid native log probabilities: {key}")
        require(max(abs(math.exp(logp) - prob) for logp, prob in zip(lp, p)) < PROBABILITY_TOLERANCE,
                f"Native log probability identity failed: {key}")
        nll = -lp[truth]
    else:
        clipped = p[truth] < NLL_FLOOR
        nll = -math.log(max(p[truth], NLL_FLOOR))
    return {"p": p, "nll": nll, "nll_clipped": clipped, "gt_zero": p[truth] == 0,
            "native_logp": lp is not None, "source": source}


def _numeric_metrics(truth: Sequence[float], estimate: Sequence[float]) -> dict[str, float | None]:
    n = len(truth)
    return {
        "pearson": pearson(estimate, truth), "spearman": spearman(estimate, truth),
        "mae": math.fsum(abs(a - b) for a, b in zip(estimate, truth)) / n if n else None,
        "rmse": math.sqrt(math.fsum((a - b) ** 2 for a, b in zip(estimate, truth)) / n) if n else None,
    }


def task_metrics(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    require(bool(records), "Cannot score an empty task")
    first, n = records[0], len(records)
    options, values, ordered = first["options"], first.get("option_values"), first.get("ordered", False)
    require(all((r["options"], r.get("option_values"), r.get("ordered", False)) == (options, values, ordered)
                for r in records), "Cannot pool distinct task semantics")
    k = len(options)
    matrix, invalid_by_truth = [[0] * k for _ in range(k)], [0] * k
    for record in records:
        if record["pred"] is None:
            invalid_by_truth[record["y"]] += 1
        else:
            matrix[record["y"]][record["pred"]] += 1
    classes = []
    for c in range(k):
        support = sum(matrix[c]) + invalid_by_truth[c]
        predicted, tp = sum(row[c] for row in matrix), matrix[c][c]
        classes.append({"option_index": c, "option": options[c], "value": values[c] if values is not None else None,
                        "support": support, "predicted_count": predicted, "true_positive": tp,
                        "false_positive": predicted - tp, "false_negative": support - tp,
                        "invalid_predictions_for_this_truth": invalid_by_truth[c],
                        "precision": tp / predicted if predicted else 0.0,
                        "recall": tp / support if support else 0.0,
                        "f1": 2 * tp / (support + predicted) if support + predicted else 0.0})
    invalid, correct = sum(invalid_by_truth), sum(matrix[c][c] for c in range(k))
    valid_n = n - invalid
    probabilistic = [r for r in records if r["prob"] is not None]
    full_prob = len(probabilistic) == n
    user_keys = {r.get("user_hash", r.get("user_id")) for r in records}
    result = {
        "n_questions": n, "n_users": len(user_keys) if None not in user_keys else None,
        "n_correct": correct, "n_parse_valid": valid_n, "n_parse_invalid": invalid,
        "accuracy": correct / n, "macro_f1": math.fsum(c["f1"] for c in classes) / k,
        "micro_f1": 2 * correct / (n + valid_n),
        "weighted_f1": math.fsum(c["f1"] * c["support"] for c in classes) / n,
        "balanced_accuracy": math.fsum(c["recall"] for c in classes) / k if all(c["support"] for c in classes) else None,
        "per_class": classes, "confusion_matrix": matrix, "invalid_by_true_class": invalid_by_truth,
        "probability_coverage": len(probabilistic), "probability_coverage_fraction": len(probabilistic) / n,
        "probability_status": "GENUINE_FULL_COHORT" if full_prob else "NA_INCOMPLETE_OR_NO_GENUINE_PROBABILITIES",
        "probability_sources": sorted({r["prob"]["source"] for r in probabilistic}),
        "nll": math.fsum(r["prob"]["nll"] for r in probabilistic) / n if full_prob else None,
        "nll_floor": NLL_FLOOR, "nll_floor_clipped_count": sum(r["prob"]["nll_clipped"] for r in probabilistic),
        "gt_zero_probability_count": sum(r["prob"]["gt_zero"] for r in probabilistic),
        "native_logp_count": sum(r["prob"]["native_logp"] for r in probabilistic),
        "brier_multiclass_sum": math.fsum(math.fsum((p - (c == r["y"])) ** 2 for c, p in enumerate(r["prob"]["p"]))
                                          for r in probabilistic) / n if full_prob else None,
        "rps": None, "hard_pearson": None, "hard_spearman": None, "hard_mae": None, "hard_rmse": None,
        "expected_pearson": None, "expected_spearman": None, "expected_mae": None, "expected_rmse": None,
        "hard_valid_only": {"n_questions": valid_n, "status": "CONDITIONAL_DIAGNOSTIC_NOT_FULL_COHORT"},
        "positive_class_index": 1 if k == 2 and values == [0, 1] else None,
        "positive_f1": classes[1]["f1"] if k == 2 and values == [0, 1] else None,
        "mcc": None, "auc": None,
    }
    numeric = values is not None and len(values) == k and all(type(v) in (int, float) and math.isfinite(v) for v in values)
    comparable = numeric and (ordered or values == [0, 1])
    if comparable:
        truth = [values[r["y"]] for r in records]
        valid = [r for r in records if r["pred"] is not None]
        diagnostic = _numeric_metrics([values[r["y"]] for r in valid], [values[r["pred"]] for r in valid])
        result["hard_valid_only"].update(diagnostic)
        if invalid == 0:
            hard = _numeric_metrics(truth, [values[r["pred"]] for r in records])
            result.update({"hard_" + field: value for field, value in hard.items()})
        if full_prob:
            expected = _numeric_metrics(truth, [math.fsum(p * v for p, v in zip(r["prob"]["p"], values)) for r in records])
            result.update({"expected_" + field: value for field, value in expected.items()})
        if k == 2 and values == [0, 1]:
            result["mcc"] = result["hard_pearson"]
            result["hard_valid_only"]["mcc"] = diagnostic["pearson"]
            if full_prob:
                result["auc"] = binary_auc([r["y"] for r in records], [r["prob"]["p"][1] for r in records])
    if ordered and full_prob:
        require(numeric and all(a < b for a, b in zip(values, values[1:])), "Ordered option values must increase")
        total = 0.0
        for record in records:
            cumulative = 0.0
            for c in range(k - 1):
                cumulative += record["prob"]["p"][c]
                total += (cumulative - (record["y"] <= c)) ** 2 / (k - 1)
        result["rps"] = total / n
    result["numeric_scale"] = values if comparable else None
    result["value_interpretation"] = (
        "Ordinal band codes 0..5; not continuous playback/duration ratios"
        if first.get("domain") == "kuairec" and first.get("task") == "watch_ratio"
        else "Original option values; binary correlation is within-action phi for hard 0/1 choices"
        if values == [0, 1] else "Original ordered option values" if comparable else "Unordered categorical task"
    )
    return result


def score(inputs_path: str | Path, labels_path: str | Path, prediction_paths: Sequence[str | Path],
          expected_hashes: dict[str, Any] | None = None, model_id: str | None = None) -> dict[str, Any]:
    """Score exactly one model on exactly the input UID set; fail closed on mismatch.

    expected_hashes optionally contains SHA256 fields inputs, labels and predictions
    (the latter a mapping from prediction file basename to digest; repeated
    basenames are disambiguated as '<zero-based shard index>:<basename>'). File hashes are
    of physical bytes, including compression if the caller passes a .gz file.
    """
    require(bool(prediction_paths), "At least one prediction file is required")
    paths = [Path(path) for path in prediction_paths]
    unique_names = len({path.name for path in paths}) == len(paths)
    hashes = {"inputs": sha(inputs_path), "labels": sha(labels_path),
              "predictions": {path.name if unique_names else f"{i}:{path.name}": sha(path) for i, path in enumerate(paths)}}
    if expected_hashes is not None:
        for field in ("inputs", "labels", "predictions"):
            if field in expected_hashes:
                require(hashes[field] == expected_hashes[field], f"SHA256 mismatch: {field}")
    inputs = indexed(inputs_path, ("row_uid", "domain", "task", "options", "option_values", "ordered", "user_hash", "user_id", "input_sha256"))
    labels = indexed(labels_path)
    require(set(inputs) == set(labels), "Input/label sidecar UIDs differ")
    predictions, model_ids = {}, set()
    for path in paths:
        for key, row in indexed(path).items():
            require(key not in predictions, f"Repeated prediction across shards: {key}")
            predictions[key] = row
            claimed_model = row.get("model_id", row.get("model"))
            if claimed_model is not None:
                require(isinstance(claimed_model, str) and bool(claimed_model), f"Invalid model identity: {key}")
                model_ids.add(claimed_model)
    require(len(model_ids) <= 1, "Mixed model identities; score each model separately")
    if model_id is not None:
        require(not model_ids or model_ids == {model_id}, "Expected model_id differs from predictions")
    model_id = model_id or next(iter(model_ids), None)
    require(set(predictions) == set(inputs),
            f"Exact coverage required: missing={len(set(inputs) - set(predictions))}, extra={len(set(predictions) - set(inputs))}")
    groups = defaultdict(list)
    for key, inp in inputs.items():
        prediction, gt = predictions[key], labels[key]
        for field in ("domain", "task"):
            require(isinstance(inp.get(field), str) and bool(inp[field]), f"Input {field} missing: {key}")
            require(prediction.get(field) == inp[field], f"Prediction {field} mismatch: {key}")
            if field in gt:
                require(gt[field] == inp[field], f"GT {field} mismatch: {key}")
        require(prediction.get("test_labels_read", False) is False, f"Inference claimed test label access: {key}")
        require(prediction.get("infrastructure_error", False) is False,
                f"Infrastructure/API error must be resumed before scoring: {key}")
        if "input_sha256" in prediction and "input_sha256" in inp:
            require(prediction["input_sha256"] == inp["input_sha256"], f"Visible-input SHA256 mismatch: {key}")
        options = inp.get("options")
        require(isinstance(options, list) and len(options) >= 2 and all(isinstance(v, str) for v in options), f"Invalid options: {key}")
        k, truth = len(options), gt.get("label_index", gt.get("answer_index"))
        require(type(truth) is int and 0 <= truth < k and type(gt.get("n_options", k)) is int and gt.get("n_options", k) == k,
                f"Bad GT index/n_options: {key}")
        require(type(inp.get("ordered", False)) is bool, f"ordered must be boolean: {key}")
        values = inp.get("option_values")
        require(values is None or isinstance(values, list) and len(values) == k, f"option_values length mismatch: {key}")
        hard = choice(prediction, k, key)
        prob = probability(prediction, k, truth, key)
        groups[(inp["domain"], inp["task"])].append({**inp, "y": truth, "pred": hard, "prob": prob})
    tasks = {domain + "__" + task: {"domain": domain, "task": task, **task_metrics(records)}
             for (domain, task), records in sorted(groups.items())}
    domain_tasks = defaultdict(list)
    for task in tasks.values():
        domain_tasks[task["domain"]].append(task)
    domains = {}
    for domain, ts in sorted(domain_tasks.items()):
        n, valid_n, correct = (sum(t[field] for t in ts) for field in ("n_questions", "n_parse_valid", "n_correct"))
        full_prob = all(t["probability_coverage"] == t["n_questions"] for t in ts)
        domains[domain] = {
            "n_questions": n, "n_tasks": len(ts), "n_correct": correct,
            "n_parse_valid": valid_n, "n_parse_invalid": n - valid_n,
            "accuracy": correct / n,
            "task_mean_macro_f1": math.fsum(t["macro_f1"] for t in ts) / len(ts),
            "micro_f1": 2 * correct / (n + valid_n),
            "probability_coverage": sum(t["probability_coverage"] for t in ts),
            "nll": math.fsum(t["nll"] * t["n_questions"] for t in ts) / n if full_prob else None,
            "brier_multiclass_sum": math.fsum(t["brier_multiclass_sum"] * t["n_questions"] for t in ts) / n if full_prob else None,
            "correlation_note": "Within-task only; never pool different actions or task scales",
        }
        for field in ("hard_pearson", "hard_spearman", "expected_pearson", "expected_spearman", "hard_mae", "expected_mae", "rps"):
            domains[domain][field] = ts[0][field] if len(ts) == 1 else None
    return {
        "schema": "usersim_api_benchmark_score_v1", "status": "PASS", "model_id": model_id,
        "at_utc": datetime.now(timezone.utc).isoformat(), "n_questions": len(inputs),
        "domains": domains, "tasks": tasks, "sources_sha256": hashes,
        "cohort_semantics_sha256": cohort_semantics_sha256(inputs, labels),
        "scorer_sha256": sha(__file__), "GPU_or_model_imported": False,
        "protocol": {
            "coverage": "Exact fixed UID coverage for one model; no dropped invalid answers or replacement priors",
            "domain_accuracy": "Question-weighted correct/N including invalid",
            "f1": "All declared classes; invalid contributes truth FN and no class FP; domain F1 is task-equal mean of task Macro-F1",
            "micro_f1": "2*correct/(N+number of valid predictions); differs from accuracy when invalid answers exist",
            "balanced_accuracy": "Mean declared-class recall, NA if any GT class has no support",
            "probabilities": "Genuine model/API probabilities with declared source only; no answer-derived one-hot or self-reported probabilities",
            "probability_provenance": "Source labels are declarations, not independent authentication of raw provider evidence; retain raw API evidence and API configuration for audit",
            "correlation": "Within numeric task only; H=hard option value, E=genuine probability-weighted expectation; constant vectors undefined",
            "invalid_correlation": "Full H correlation/MAE NA if any invalid; hard_valid_only is a separate conditional diagnostic with N",
            "nll": "Natural-log nats; actual supplied finite log-probs preferred, otherwise explicit 1e-15 GT-probability floor with clip counts",
            "brier": "Sum of squared errors over all K classes, then question mean",
            "rps": "For ordered tasks only: cumulative squared errors averaged over K-1 thresholds and questions",
            "overall": "No pooled cross-domain/class correlation or F1 is reported",
        },
    }


score_files = score


def compare_references(result: dict[str, Any], references: dict[str, Any]) -> dict[str, Any]:
    """Return same-cohort, same-estimator deltas; reject incompatible reference sets."""
    require(result.get("cohort_semantics_sha256") is not None and
            result["cohort_semantics_sha256"] == references.get("cohort_semantics_sha256"),
            "Reference cohort/GT/option semantics SHA256 mismatch")
    require(references.get("n_questions") == result["n_questions"], "Reference question count mismatch")
    models = references.get("models")
    require(isinstance(models, dict) and bool(models), "Reference models missing")
    comparison = []
    for ref_id, ref in models.items():
        for scope in ("domains", "tasks"):
            require(set(result[scope]) == set(ref.get(scope, {})), f"Reference {scope} mismatch: {ref_id}")
            for key, observed in result[scope].items():
                baseline = ref[scope][key]
                require(observed["n_questions"] == baseline["n_questions"], f"Reference group size mismatch: {ref_id}/{key}")
                domain = key if scope == "domains" else observed["domain"]
                task = None if scope == "domains" else observed["task"]
                fields = ("accuracy", "macro_f1", "hard_pearson", "hard_spearman", "expected_pearson", "expected_spearman", "nll", "brier")
                for metric in fields:
                    candidate_key = "task_mean_macro_f1" if scope == "domains" and metric == "macro_f1" else "brier_multiclass_sum" if metric == "brier" else metric
                    baseline_key = "task_mean_macro_f1" if scope == "domains" and metric == "macro_f1" and "macro_f1" not in baseline else "brier_multiclass_sum" if metric == "brier" and "brier" not in baseline else metric
                    current, previous = observed.get(candidate_key), baseline.get(baseline_key)
                    comparison.append({"reference_model": ref_id, "candidate_model": result.get("model_id"),
                                       "scope": scope, "domain": domain, "task": task, "metric": metric,
                                       "candidate": current, "reference": previous,
                                       "delta": current - previous if current is not None and previous is not None else None})
    return {"status": "SAME_COHORT_AND_ESTIMATOR", "cohort_semantics_sha256": result["cohort_semantics_sha256"],
            "note": "H compared with H and E with E only. Numeric deltas are point estimates, not significance claims. Context equivalence is pinned separately by the export audit.",
            "rows": comparison}


def _csv(path: Path, records: Sequence[dict[str, Any]], fields: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def write_reports(result: dict[str, Any], out: str | Path) -> list[Path]:
    """Write JSON plus concise domain/task/per-class CSVs and a Markdown table."""
    out = Path(out)
    stem = out.with_suffix("")
    destinations = [out] + [Path(str(stem) + suffix) for suffix in (".domains.csv", ".tasks.csv", ".per_class.csv", ".md")]
    if "reference_comparison" in result:
        destinations.append(Path(str(stem) + ".reference_comparison.csv"))
    require(not any(path.exists() for path in destinations), "Refusing to overwrite an existing score/report")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    domains = [{"domain": d, **values} for d, values in result["domains"].items()]
    tasks = list(result["tasks"].values())
    fields = ["n_questions", "n_parse_invalid", "accuracy", "micro_f1", "hard_pearson", "hard_spearman", "expected_pearson", "expected_spearman",
              "probability_coverage", "nll", "brier_multiclass_sum", "hard_mae", "expected_mae", "rps"]
    _csv(destinations[1], domains, ["domain", "n_tasks", "task_mean_macro_f1", *fields])
    _csv(destinations[2], tasks, ["domain", "task", "macro_f1", *fields, "positive_f1", "balanced_accuracy", "mcc", "auc"])
    per_class = [{"domain": t["domain"], "task": t["task"], **c} for t in tasks for c in t["per_class"]]
    _csv(destinations[3], per_class, ["domain", "task", "option_index", "option", "value", "support", "predicted_count", "true_positive",
                                    "false_positive", "false_negative", "invalid_predictions_for_this_truth", "precision", "recall", "f1"])
    def fmt(value: float | None, percent: bool = False) -> str:
        return "NA" if value is None else f"{value * 100:.2f}" if percent else f"{value:.4f}"
    lines = ["# Fixed-cohort API evaluation", "", f"Model: `{result.get('model_id') or 'unspecified'}`. N={result['n_questions']:,}. Acc/F1 are percentages; correlations are raw values. Undefined values are NA.", "",
             "| Domain | N | Invalid | Acc | Task-mean Macro-F1 | H Pearson / Spearman | E Pearson / Spearman | Genuine p N |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for d in domains:
        lines.append(f"| {d['domain']} | {d['n_questions']} | {d['n_parse_invalid']} | {fmt(d['accuracy'], True)} | {fmt(d['task_mean_macro_f1'], True)} | {fmt(d['hard_pearson'])} / {fmt(d['hard_spearman'])} | {fmt(d['expected_pearson'])} / {fmt(d['expected_spearman'])} | {d['probability_coverage']} |")
    lines += ["", "Tenrec correlations are reported separately for each action below. H and E are different estimators and must be compared in matching columns. Full-cohort H correlation is NA if any response is invalid; valid-only diagnostics and N are in JSON. KuaiRec correlation uses ordinal band codes 0–5, not raw playback ratios.", "",
              "| Domain / task | N | Invalid | Acc | Macro-F1 | H Pearson / Spearman | E Pearson / Spearman |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for t in tasks:
        lines.append(f"| {t['domain']} / {t['task']} | {t['n_questions']} | {t['n_parse_invalid']} | {fmt(t['accuracy'], True)} | {fmt(t['macro_f1'], True)} | {fmt(t['hard_pearson'])} / {fmt(t['hard_spearman'])} | {fmt(t['expected_pearson'])} / {fmt(t['expected_spearman'])} |")
    lines += ["", "Probability metrics require genuine API/model probability vectors for every question in the reported group. Do not substitute verbal confidence, one-hot answers or arbitrary priors. The JSON records source hashes and metric definitions.", ""]
    destinations[4].write_text("\n".join(lines), encoding="utf-8")
    if "reference_comparison" in result:
        _csv(destinations[5], result["reference_comparison"]["rows"],
             ["candidate_model", "reference_model", "scope", "domain", "task", "metric", "candidate", "reference", "delta"])
    return destinations


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True, help="New JSON score path; also writes CSV/Markdown sidecars")
    parser.add_argument("--model-id")
    parser.add_argument("--expected-hashes", type=Path, help="JSON object with inputs/labels/predictions SHA256s")
    parser.add_argument("--references", type=Path, help="Same-cohort frozen reference JSON; adds a comparison CSV")
    args = parser.parse_args(argv)
    expected = json.loads(args.expected_hashes.read_text(encoding="utf-8")) if args.expected_hashes else None
    result = score(args.inputs, args.labels, args.predictions, expected, args.model_id)
    if args.references:
        result["reference_comparison"] = compare_references(result, json.loads(args.references.read_text(encoding="utf-8")))
        result["reference_file_sha256"] = sha(args.references)
    outputs = write_reports(result, args.out)
    print(json.dumps({"status": result["status"], "n_questions": result["n_questions"], "outputs": [str(path) for path in outputs]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
