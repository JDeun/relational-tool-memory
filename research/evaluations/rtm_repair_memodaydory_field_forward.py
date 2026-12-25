"""Inference only. Read two physical endpoints, then test one signed update."""

import numpy as np
import torch

PLANS = ((28, 31, 33), (25, 28, 30))
ARMS = ("base", "write", "reverse", "erase", "reapply", "virtual", "full", "joint")
C = 0.25


def _unit(x):
    scale = np.max(np.abs(x), axis=-1, keepdims=True)
    scaled = x / np.where(scale == 0, 1.0, scale)
    length = np.linalg.norm(scaled, axis=-1, keepdims=True)
    return scaled / np.where(length == 0, 1.0, length)


def _read(rows, weights):
    # Each physical pair uses its own coefficient row, even if two of
    # the fitted heads happen to be equal.
    return (rows.reshape(4, 2, -1) @ weights[:, :, None]).reshape(8)


def _shrink(x, t):
    return np.divide(x, np.hypot(x, t), out=np.zeros_like(x), where=t > 0)


def _proposal(earlier, source, params):
    h = source.astype(np.float64)
    length = np.linalg.norm(h, axis=1)
    if (length == 0).any():
        raise ValueError("Zero source endpoint")
    current = _unit(h)
    motion = _unit(current - _unit(earlier.astype(np.float64)))
    left, right = current[::2], current[1::2]
    pairs = np.concatenate((np.abs(left - right), left * right), axis=1)
    level = _read(current, params["level"])
    trend = _read(motion, params["trend"])
    relation = (pairs[:, None, :] @ params["relation"][:, :, None]).reshape(4)

    a, b, c = params["scales"].T
    unary = (_shrink(level, a.repeat(2)) + _shrink(trend, b.repeat(2))) * 0.5
    q = _shrink(relation, c)
    partner = unary.reshape(4, 2)[:, ::-1].ravel()
    message = np.arctanh(np.tanh(q.repeat(2)) * np.tanh(partner))
    cap = 0.05 * length.reshape(4, 2).min(axis=1).repeat(2)
    amplitude = np.where(np.abs(level) < C, cap * message, 0.0)

    norms = np.array([np.linalg.norm(row) for row in params["level"]])
    if (norms < np.sqrt(np.finfo(float).tiny)).any() or not np.isfinite(norms).all():
        raise ValueError("No usable write direction")
    vectors = params["level"] / norms[:, None]
    proposed = amplitude[:, None] * vectors.repeat(2, axis=0)
    return {
        "level": level,
        "trend": trend,
        "relation": relation,
        "message": message,
        "amplitude": amplitude,
        "joint": unary + message,
    }, proposed


@torch.no_grad()
def forward(net, ids, loc, plan, params, arm):
    """Run one physical batch with four ordered pairs and frozen FP64 heads.

    The proposed amplitude is signed and shared by all controls. Delta records
    the actual FP32 vector offered to Field, while post includes addition
    rounding. Tail is zero for rows that never reach the final model read.
    """
    ref = net.w["model.embed_tokens.weight"]
    d = ref.shape[1]
    widths = {"level": d, "trend": d, "relation": 2 * d, "late": d, "scales": 3}
    if (
        ref.device.type != "cpu"
        or ref.dtype != torch.float32
        or not isinstance(arm, str)
        or arm not in ARMS
        or not isinstance(plan, tuple)
        or any(type(j) is not int for j in plan)
        or plan not in PLANS
        or not isinstance(params, dict)
        or params.keys() != widths.keys()
        or any(
            not isinstance(params[k], np.ndarray)
            or params[k].dtype != np.float64
            or params[k].shape != (4, width)
            or not np.isfinite(params[k]).all()
            for k, width in widths.items()
        )
        or (params["scales"] < 0).any()
    ):
        raise ValueError(
            "Expected an FP32 CPU model, known plan, arm and four FP64 heads"
        )

    log = {}
    virtual = None

    def writer(earlier, source):
        nonlocal virtual
        a, h = earlier.numpy(), source.numpy()
        signals, proposed = _proposal(a, h, params)
        if arm == "virtual":
            virtual = proposed
        if arm in ("erase", "reapply"):
            proposed.fill(0)
            if arm == "reapply":
                signals, proposed = _proposal(a, h, params)
        if arm == "reverse":
            proposed = -proposed
        if arm in ("base", "virtual", "joint"):
            delta = torch.zeros_like(source)
        else:
            delta = torch.from_numpy(proposed.astype(np.float32))
        post = torch.where(delta != 0, source + delta, source)
        log.update(
            earlier=a, source=h, delta=delta.numpy(), post=post.numpy(), **signals
        )
        return delta

    def select(j, h):
        if j != plan[2] or "source" not in log:
            raise RuntimeError("Missing write or wrong exit")
        g = h.numpy().astype(np.float64)
        if arm == "virtual":
            g += virtual
        if not np.any(g != 0, axis=1).all():
            raise ValueError("Zero exit endpoint")
        score = _read(_unit(g), params["late"])
        pending = np.abs(score) < C
        if arm == "full":
            pending.fill(True)
        if arm == "joint":
            chosen = log["amplitude"] != 0
            score[chosen] = log["joint"][chosen]
            pending[chosen] = False
        log.update(exit=h.numpy(), score=score, pending=pending)
        return torch.from_numpy(pending)

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        keep, margin = net.field(ids, loc, *plan, writer, select)
    pending = log["pending"]
    if (
        not np.array_equal(keep.numpy(), np.flatnonzero(pending))
        or margin.dtype != torch.float32
        or margin.shape != keep.shape
    ):
        raise RuntimeError("Unexpected retained margins or row order")
    tail = np.zeros(8, np.float32)
    tail[pending] = margin.numpy()
    final = np.where(pending, tail, log["score"])
    log.update(tail=tail, final=final, bits=final > 0)
    if not all(np.isfinite(t).all() for t in log.values()):
        raise ArithmeticError("Nonfinite two-site trace")
    return log
