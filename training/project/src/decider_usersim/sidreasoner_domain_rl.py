"""Exact, nominal candidate reward for the independent author-split RL runs."""
from __future__ import annotations

import hashlib
import math
import random

import numpy as np
import torch


STAT_NAMES = ("loss", "reward_loss", "expected_reward", "p_gt", "ce", "accuracy",
              "entropy", "normalized_entropy", "mean_confidence",
              "weighted_reward_loss", "weighted_ce_loss")


def exact_reward_loss(logits, golds, nopts):
    """Question-mean 0.8*(1-p(GT)) + 0.2*CE; no sampling or reference."""
    if logits.ndim != 2 or golds.ndim != 1 or nopts.shape != golds.shape or len(logits) != len(golds):
        raise ValueError("Expected one categorical distribution and gold per question")
    if not len(golds) or bool(((nopts < 2) | (nopts > logits.shape[-1]) | (golds < 0) | (golds >= nopts)).any()):
        raise ValueError("Invalid nominal choice cardinality or gold index")
    mask = torch.arange(logits.shape[-1], device=logits.device)[None, :] < nopts[:, None]
    values = logits.float().masked_fill(~mask, float("-inf"))
    if not bool(torch.isfinite(values[mask]).all()):
        raise FloatingPointError("Nonfinite valid option logits")
    logs = torch.log_softmax(values, dim=-1)
    probabilities = logs.exp()
    log_gt = logs.gather(1, golds[:, None]).squeeze(1)
    p_gt, ce = log_gt.exp(), -log_gt
    reward_loss = 1.0 - p_gt
    loss = .8 * reward_loss + .2 * ce
    entropy = -(probabilities * logs.masked_fill(~mask, 0.)).sum(-1)
    stats = {"loss": loss, "reward_loss": reward_loss, "expected_reward": p_gt,
             "p_gt": p_gt, "ce": ce,
             "accuracy": (values.argmax(-1) == golds).float(), "entropy": entropy,
             "normalized_entropy": entropy / nopts.float().log(),
             "mean_confidence": probabilities.max(-1).values,
             "weighted_reward_loss": .8 * reward_loss, "weighted_ce_loss": .2 * ce}
    return loss.mean(), {name: value.detach() for name, value in stats.items()}


def state_digest(value):
    """Stable optimizer/RNG fingerprint, unaffected by CPU/GPU tensor placement."""
    digest = hashlib.sha256()
    def visit(item):
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(b"tensor" + str(tensor.dtype).encode() + repr(tuple(tensor.shape)).encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, np.ndarray):
            digest.update(b"array" + str(item.dtype).encode() + repr(item.shape).encode() + item.tobytes())
        elif isinstance(item, dict):
            digest.update(b"dict")
            for key in sorted(item, key=lambda key: (type(key).__name__, repr(key))):
                visit(key); visit(item[key])
        elif isinstance(item, (tuple, list)):
            digest.update(type(item).__name__.encode() + str(len(item)).encode())
            for child in item:
                visit(child)
        elif item is None or isinstance(item, (str, int, float, bool)):
            digest.update(type(item).__name__.encode() + repr(item).encode() + b";")
        else:
            raise TypeError("Unsupported fingerprint value: " + type(item).__name__)
    visit(value)
    return digest.hexdigest()


def validate_cursor(progress, size, batch_size, epochs=2):
    steps = math.ceil(size / batch_size)
    epoch, cursor = progress["epoch"], progress["next_batch"]
    if not 0 <= epoch <= epochs or not 0 <= cursor < steps or (epoch == epochs and cursor):
        raise ValueError("Invalid epoch or batch cursor")
    if progress["update"] != epoch * steps + cursor:
        raise ValueError("Update differs from epoch/batch cursor")
    if progress["questions_seen"] != epoch * size + min(cursor * batch_size, size):
        raise ValueError("Question count differs from exact epoch coverage")
    if progress["epoch_endpoint"] != bool(epoch > 0 and cursor == 0):
        raise ValueError("Invalid epoch endpoint flag")


def capture_cpu_rng():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}


def restore_cpu_rng(state):
    random.setstate(state["python"]); np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])


def cpu_resume_smoke():
    """Real AdamW/backward and serialized RNG replay, without a GPU or base model."""
    import io
    random.seed(917); np.random.seed(917); torch.manual_seed(917)
    parameter = torch.nn.Parameter(torch.randn(5, 10))
    optimizer = torch.optim.AdamW([parameter], lr=.003, betas=(.9, .95), weight_decay=0.)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(.1, 1. - step / 10))
    gold = torch.arange(5); counts = torch.full((5,), 10)
    def update(p, opt, sched):
        # Deliberately exercise all three RNGs so the restoration proof is meaningful.
        noise = torch.randn_like(p) * .01 + float(np.random.random() + random.random()) * .01
        opt.zero_grad(set_to_none=True)
        value, _ = exact_reward_loss(p + noise, gold, counts)
        value.backward(); opt.step(); sched.step()
        return float(value.detach())
    update(parameter, optimizer, scheduler)
    saved = {"parameter": parameter.detach().clone(), "optimizer": optimizer.state_dict(),
             "scheduler": scheduler.state_dict(), "rng": capture_cpu_rng()}
    stream = io.BytesIO(); torch.save(saved, stream); stream.seek(0)
    expected_loss = update(parameter, optimizer, scheduler)
    expected = state_digest({"p": parameter.detach(), "o": optimizer.state_dict(),
                             "s": scheduler.state_dict(), "rng": capture_cpu_rng()})
    state = torch.load(stream, map_location="cpu", weights_only=False)
    resumed = torch.nn.Parameter(state["parameter"].clone())
    opt = torch.optim.AdamW([resumed], lr=.003, betas=(.9, .95), weight_decay=0.)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: max(.1, 1. - step / 10))
    opt.load_state_dict(state["optimizer"]); sched.load_state_dict(state["scheduler"])
    restore_cpu_rng(state["rng"])
    actual_loss = update(resumed, opt, sched)
    actual = state_digest({"p": resumed.detach(), "o": opt.state_dict(),
                           "s": sched.state_dict(), "rng": capture_cpu_rng()})
    if expected != actual or actual_loss != expected_loss:
        raise ValueError("CPU optimizer/scheduler/RNG replay is not exact")
    return {"status": "PASS", "optimizer": "actual torch AdamW", "gradient": "actual backward",
            "serialized_state": True, "rng_streams": ["python", "numpy", "torch"],
            "next_update_bitwise_equal": True, "state_sha256": actual, "next_loss": actual_loss}
