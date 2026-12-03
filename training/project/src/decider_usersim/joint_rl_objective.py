"""Exact, finite-option Joint-RL reward optimization and CPU evaluation.

``joint_rl_loss(logits, golds, nopts, ordered, reference_probs)`` returns a
differentiable batch-mean scalar and detached per-example metric tensors.
Inputs have shapes [B, K], [B], [B], [B], [B, K]. ``ordered`` is boolean;
the caller must put ordinal options in semantic order before constructing the
native Decider input. Nominal tasks (including MMLU) use exact-match rewards.

The fixed objective is 0.7 * (-E[R]) + 0.3 * CE + 0.001 * KL(p || reference),
at temperature 1, without advantage standardization. The reference is a frozen
joint-SFT initialization distribution, not a teacher label. Valid reference probabilities must
be positive; probabilities of padded options must be exactly zero. Nothing is
silently clipped, renormalized, or differentiated through the reference.

``summarize_joint_rl_metrics(records)`` accepts CPU dictionaries containing
sample_id/domain/action/n_options/correct_index/ordered/probabilities/
reference_probabilities and optional numeric ``option_values``. It returns
JSON-finite overall, domain, and action metrics. Option classes are namespaced
by domain/action, so unrelated options are never conflated when computing F1.
Ordinal correlations are reported separately per task, using actual values
when supplied; they are never pooled across incompatible rating scales.
"""
from __future__ import annotations

from collections import defaultdict
import math
from typing import Iterable

import numpy as np
from scipy.stats import pearsonr, spearmanr
import torch
import torch.nn.functional as F

REWARD_WEIGHT = 0.7
CE_WEIGHT = 0.3
KL_WEIGHT = 0.001


def _validate_targets(golds, nopts, ordered, batch, width, device):
    for name, value in (("golds", golds), ("nopts", nopts), ("ordered", ordered)):
        if not isinstance(value, torch.Tensor) or value.shape != (batch,) or value.device != device:
            raise ValueError(f"{name} must have shape [B] on the logits device")
    if golds.dtype not in (torch.int32, torch.int64) or nopts.dtype not in (torch.int32, torch.int64):
        raise ValueError("golds and nopts must be integer tensors")
    if ordered.dtype != torch.bool:
        raise ValueError("ordered must be a boolean tensor")
    if bool(torch.any(nopts < 2)) or bool(torch.any(nopts > width)):
        raise ValueError("Each example must have between 2 and K valid options")
    if bool(torch.any(golds < 0)) or bool(torch.any(golds >= nopts)):
        raise ValueError("Gold index is outside the valid options")


def option_rewards(golds, nopts, ordered, width=None, *, dtype=torch.float32):
    """Build [B,K] rewards: linear ordinal proximity or nominal exact match.

    Padded rewards are zero. For K=2 ordinal rewards equal exact match.
    ``option_values`` do not enter this index-based reward; data preparation
    must verify semantic order and equal spacing for numeric ordinal ratings.
    """
    if not isinstance(nopts, torch.Tensor) or nopts.ndim != 1 or not nopts.numel():
        raise ValueError("nopts must be a nonempty vector")
    width = int(nopts.max().item()) if width is None else width
    if type(width) is not int or width < 2 or dtype not in (torch.float32, torch.float64):
        raise ValueError("Invalid reward width or floating dtype")
    _validate_targets(golds, nopts, ordered, len(nopts), width, nopts.device)
    columns = torch.arange(width, device=nopts.device)[None, :]
    distance = (columns - golds[:, None]).abs().to(dtype)
    linear = 1.0 - distance / (nopts[:, None] - 1).to(dtype)
    rewards = torch.where(ordered[:, None], linear, (distance == 0).to(dtype))
    return rewards.masked_fill(columns >= nopts[:, None], 0.0)


def joint_rl_loss(logits, golds, nopts, ordered, reference_probs):
    """Return the fixed Joint-RL objective and detached per-row metrics.

    Padded logits may contain any value (including NaN/inf); they contribute
    neither probability nor gradient. Valid logits must be finite. Calculations
    promote low precision logits to float32 and preserve float64 for tests.
    """
    if (not isinstance(logits, torch.Tensor) or logits.ndim != 2
            or not logits.is_floating_point() or not logits.shape[0] or logits.shape[1] < 2):
        raise ValueError("logits must be a nonempty floating [B,K] tensor")
    batch, width = logits.shape
    _validate_targets(golds, nopts, ordered, batch, width, logits.device)
    if not isinstance(reference_probs, torch.Tensor) or reference_probs.shape != logits.shape:
        raise ValueError("Reference probabilities must have exactly the logits shape")
    mask = torch.arange(width, device=logits.device)[None, :] < nopts[:, None]
    if not bool(torch.isfinite(logits[mask]).all()):
        raise ValueError("Valid logits must be finite")
    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    values = logits.to(dtype)
    logp = F.log_softmax(values.masked_fill(~mask, -torch.inf), dim=-1).masked_fill(~mask, 0.0)
    if not bool(torch.isfinite(logp[mask]).all()):
        raise ValueError("Valid log-probabilities overflowed the computation dtype")
    p = logp.exp().masked_fill(~mask, 0.0)

    # Validate and take logs before lowering precision, so tiny positive fp64
    # cached probabilities do not become zero solely through an fp32 cast.
    q = reference_probs.detach().to(device=logits.device, dtype=torch.float64)
    if (not bool(torch.isfinite(q).all()) or bool(torch.any(q[mask] <= 0))
            or bool(torch.any(q[~mask] != 0))
            or not torch.allclose(q.sum(-1), torch.ones(batch, dtype=q.dtype, device=q.device), atol=1e-6, rtol=0)):
        raise ValueError("Reference must be normalized, positive on valid options, and zero on padding")
    logq = q.masked_fill(~mask, 1.0).log().to(dtype)
    q = q.to(dtype)
    rewards = option_rewards(golds, nopts, ordered, width, dtype=dtype)
    expected = (p * rewards).sum(-1)
    reference_expected = (q * rewards).sum(-1)
    ce = -logp.gather(1, golds.long()[:, None]).squeeze(1)
    kl = (p * (logp - logq)).sum(-1)
    entropy = -(p * logp).sum(-1)
    pred = p.argmax(-1)
    greedy_reward = rewards.gather(1, pred[:, None]).squeeze(1)
    advantage_variance = (p * (rewards - expected[:, None]).square()).sum(-1)
    reward_loss = -expected
    weighted_reward = REWARD_WEIGHT * reward_loss
    weighted_ce = CE_WEIGHT * ce
    weighted_kl = KL_WEIGHT * kl
    rows = weighted_reward + weighted_ce + weighted_kl
    metrics = {
        "loss": rows, "expected_reward": expected, "greedy_reward": greedy_reward,
        "reference_expected_reward": reference_expected, "reward_gain": expected - reference_expected,
        "ce": ce, "kl": kl, "entropy": entropy,
        "normalized_entropy": entropy / nopts.to(dtype).log(),
        "mean_confidence": p.max(-1).values, "accuracy": (pred == golds).to(dtype),
        "advantage_variance": advantage_variance,
        "reference_agreement": (pred == q.argmax(-1)).to(dtype),
        "reference_accuracy": (q.argmax(-1) == golds).to(dtype),
        "reference_greedy_reward": rewards.gather(1, q.argmax(-1)[:, None]).squeeze(1),
        "correct_probability": p.gather(1, golds.long()[:, None]).squeeze(1),
        "expected_regret": 1.0 - expected, "reward_loss": reward_loss,
        "weighted_reward_loss": weighted_reward, "weighted_ce_loss": weighted_ce,
        "weighted_kl_loss": weighted_kl,
        "ordinal_distance": torch.where(ordered, 1.0 - greedy_reward, 0.0),
        "expected_ordinal_distance": torch.where(ordered, 1.0 - expected, 0.0),
    }
    return rows.mean(), {name: value.detach() for name, value in metrics.items()}


def _finite(value):
    value = float(value)
    return value if math.isfinite(value) else None


def _correlation(truth, predicted, *, ranked=False):
    if len(truth) < 2 or np.ptp(truth) == 0 or np.ptp(predicted) == 0:
        return None
    return _finite((spearmanr if ranked else pearsonr)(truth, predicted).statistic)


def _cpu_record(record):
    required = ("sample_id", "domain", "action", "n_options", "correct_index", "ordered",
                "probabilities", "reference_probabilities")
    if any(key not in record for key in required):
        raise ValueError("Missing Joint-RL evaluation record fields")
    k, gold, ordered = record["n_options"], record["correct_index"], record["ordered"]
    if (type(k) is not int or k < 2 or type(gold) is not int or not 0 <= gold < k
            or type(ordered) is not bool
            or any(not isinstance(record[key], str) or not record[key] for key in ("sample_id", "domain", "action"))):
        raise ValueError("Invalid Joint-RL evaluation record identity/targets")
    p, q = (np.asarray(record[key], dtype=np.float64) for key in ("probabilities", "reference_probabilities"))
    for name, vector in (("current", p), ("reference", q)):
        if (vector.shape != (k,) or not np.isfinite(vector).all() or (vector < 0).any()
                or not np.isclose(vector.sum(), 1., rtol=0, atol=1e-6)):
            raise ValueError(f"Invalid {name} option distribution")
    if (q <= 0).any():
        raise ValueError("Reference probabilities must be positive on every valid option")
    supplied_values = record.get("option_values")
    values = np.asarray(np.arange(k) if supplied_values is None else supplied_values, dtype=np.float64)
    if values.shape != (k,) or not np.isfinite(values).all():
        raise ValueError("option_values must provide one finite numeric value per option")
    if ordered and (np.diff(values) <= 0).any():
        raise ValueError("Ordinal option values must be in increasing semantic order")
    if ordered and not np.allclose(np.diff(values), np.diff(values)[0], atol=1e-8, rtol=1e-7):
        raise ValueError("Linear index rewards require equally spaced ordinal values")
    reward = 1. - np.abs(np.arange(k) - gold) / (k - 1) if ordered else (np.arange(k) == gold).astype(float)
    expected, ref_expected = float(p @ reward), float(q @ reward)
    pred = int(p.argmax())
    positive = p > 0
    entropy = float(-(p[positive] * np.log(p[positive])).sum())
    kl = float((p[positive] * (np.log(p[positive]) - np.log(q[positive]))).sum())
    ce = float(-np.log(p[gold])) if p[gold] > 0 else math.inf
    onehot = np.eye(k, dtype=np.float64)[gold]
    result = dict(record, _p=p, _q=q, _values=values, _pred=pred)
    result["_metrics"] = {
        "loss": -REWARD_WEIGHT * expected + CE_WEIGHT * ce + KL_WEIGHT * kl,
        "expected_reward": expected, "greedy_reward": float(reward[pred]),
        "reference_expected_reward": ref_expected, "reward_gain": expected - ref_expected,
        "ce": ce, "kl": kl, "entropy": entropy, "normalized_entropy": entropy / math.log(k),
        "mean_confidence": float(p[pred]), "accuracy": float(pred == gold),
        "advantage_variance": float(p @ (reward - expected) ** 2),
        "reference_agreement": float(pred == int(q.argmax())), "expected_regret": 1. - expected,
        "reference_accuracy": float(int(q.argmax()) == gold),
        "reference_greedy_reward": float(reward[int(q.argmax())]), "correct_probability": float(p[gold]),
        "reward_loss": -expected, "weighted_reward_loss": -REWARD_WEIGHT * expected,
        "weighted_ce_loss": CE_WEIGHT * ce, "weighted_kl_loss": KL_WEIGHT * kl,
        "ordinal_distance": 1. - float(reward[pred]) if ordered else 0.,
        "expected_ordinal_distance": 1. - expected if ordered else 0.,
        "brier_score": float(((p - onehot) ** 2).sum()),
    }
    return result


def _summarize_group(records, calibration_bins):
    if not records:
        return {"n": 0, "accuracy": None, "macro_f1": None, "micro_f1": None,
                "nll": None, "brier_score": None, "ece": None, "per_class": [], "ordinal_by_task": {}}
    n = len(records)
    result = {"n": n}
    for name in records[0]["_metrics"]:
        result[name] = _finite(math.fsum(record["_metrics"][name] for record in records) / n)
    result["nll"] = result["ce"]
    result["n_zero_probability_gt"] = sum(record["_p"][record["correct_index"]] == 0 for record in records)
    result["n_zero_probability_gt"] = int(result["n_zero_probability_gt"])
    bins = [[] for _ in range(calibration_bins)]
    for record in records:
        confidence = record["_metrics"]["mean_confidence"]
        bins[min(int(confidence * calibration_bins), calibration_bins - 1)].append(record)
    result["ece"] = sum(abs(sum(r["_metrics"]["accuracy"] for r in group) / len(group)
                            - sum(r["_metrics"]["mean_confidence"] for r in group) / len(group)) * len(group) / n
                        for group in bins if group)
    result["ece_bins"] = calibration_bins
    tasks = defaultdict(list)
    for record in records:
        tasks[(record["domain"], record["action"])].append(record)
    per_class, ordinal = [], {}
    for (domain, action), group in sorted(tasks.items()):
        k = group[0]["n_options"]
        truth = np.asarray([record["correct_index"] for record in group])
        predicted = np.asarray([record["_pred"] for record in group])
        for index in range(k):
            tp = int(((truth == index) & (predicted == index)).sum())
            support, predicted_n = int((truth == index).sum()), int((predicted == index).sum())
            fp, fn = predicted_n - tp, support - tp
            precision = tp / predicted_n if predicted_n else 0.
            recall = tp / support if support else 0.
            per_class.append({"domain": domain, "action": action, "class_index": index,
                              "class_value": float(group[0]["_values"][index]), "support": support,
                              "predicted": predicted_n, "precision": precision, "recall": recall,
                              "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.,
                              "accuracy_ovr": (len(group) - fp - fn) / len(group)})
        if group[0]["ordered"]:
            y = np.asarray([record["_values"][record["correct_index"]] for record in group])
            hard = np.asarray([record["_values"][record["_pred"]] for record in group])
            expected = np.asarray([record["_p"] @ record["_values"] for record in group])
            ordinal[f"{domain}/{action}"] = {
                "n": len(group), "option_values": group[0]["_values"].tolist(),
                "hard_mae": float(np.abs(hard - y).mean()), "expected_mae": float(np.abs(expected - y).mean()),
                "hard_pearson": _correlation(y, hard), "expected_pearson": _correlation(y, expected),
                "hard_spearman": _correlation(y, hard, ranked=True),
                "expected_spearman": _correlation(y, expected, ranked=True),
            }
    result["per_class"] = per_class
    result["class_namespace"] = "domain/action/option_index"
    result["macro_f1"] = sum(entry["f1"] for entry in per_class) / len(per_class)
    result["micro_f1"] = result["accuracy"]
    result["ordinal_by_task"] = ordinal
    result["n_ordinal"] = sum(len(group) for group in tasks.values() if group[0]["ordered"])
    return result


def summarize_joint_rl_metrics(records: Iterable[dict], *, calibration_bins=15):
    """Compute metrics by example, domain, and domain/action.

    Macro-F1 includes all configured options (an absent class has F1=0), and
    overall macro-F1 averages distinct task/option classes. ``accuracy_ovr``
    uses only the corresponding task as its denominator. Undefined correlation
    and infinite NLL values are None; ``n_zero_probability_gt`` explains the
    latter. Nominal tasks have no entries in ``ordinal_by_task``.
    """
    if type(calibration_bins) is not int or calibration_bins < 1:
        raise ValueError("calibration_bins must be a positive integer")
    checked = [_cpu_record(record) for record in records]
    ids = [record["sample_id"] for record in checked]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate evaluation sample_id")
    by_domain, by_action, contracts = defaultdict(list), defaultdict(list), {}
    for record in checked:
        domain, action = record["domain"], record["action"]
        key = (domain, action)
        contract = (record["n_options"], record["ordered"], tuple(record["_values"]))
        if key in contracts and contracts[key] != contract:
            raise ValueError("Inconsistent option semantics within a task")
        contracts[key] = contract
        by_domain[domain].append(record)
        by_action[f"{domain}/{action}"].append(record)
    return {
        "overall": _summarize_group(checked, calibration_bins),
        "by_domain": {key: _summarize_group(value, calibration_bins) for key, value in sorted(by_domain.items())},
        "by_action": {key: _summarize_group(value, calibration_bins) for key, value in sorted(by_action.items())},
    }
