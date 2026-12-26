"""RINGLET. Read a signal from the updated layer-zero convolution tail."""

import json
from collections import Counter
from typing import NamedTuple

import rtm_repair_memodaydory_teal as t
import rtm_repair_memodaydory_wagtail as w
import torch

k, g = w.k, w.g
DT = w.DT
SEEDS = range(1851101, 1851109)
TOKENS = tuple(range(16, 28))
LAGS = range(5)
BANDS = {"grid": 1 / 8, "20": 2.0**-20}


class Threshold(NamedTuple):
    column: int
    midpoint: float
    direction: float
    gap: float


def fit(points, signs):
    diff = points[1] - points[0]
    index = int(diff.abs().argmax())
    gap = float(diff[index])
    if gap == 0 or signs[0] != -signs[1]:
        raise ValueError("need two distinct points and opposite signals")
    center = float(points[:, index].mean())
    direction = float(signs[1]) * (1 if gap > 0 else -1)
    return Threshold(index, center, direction, abs(gap))


def recover(tail, lag, rule):
    """Read only the present tail, with no saved target projection."""
    if lag < 0 or tail.size(1) == 0:
        raise ValueError("nonnegative lag and nonempty tail required")
    slot = max(0, tail.size(1) - 1 - lag)
    score = (tail[:, slot, rule.column] - rule.midpoint) * rule.direction
    return score.sign(), score, slot


def step(stack, previous, ids):
    x = stack.ctx.net.w["model.embed_tokens.weight"][ids]
    count = Counter()
    updated = []
    for site, net, prev in zip(k.SITES, stack.nets, previous, strict=True):
        saved, u, q = g.project(net, prev, x, count)
        updated.append(saved)
        if site == 4:
            query = g.s.unit(q).repeat_interleave(saved.state.size(1) // q.size(1), 1)
            raw, _ = g.o.read(saved.state, query, None, "clean")
            gate = g.F.silu(net.linear(g.cache._MIX + "z_proj", u))
            group = (gate * raw.flatten(1)).reshape(
                len(x), net.c["linear_num_key_heads"], -1
            )
            return tuple(updated), group[:, 0]
        x = g.emit(net, site, x, u, q, saved.state, count)
    raise ValueError("missing final layer")


def assess(net, y, neutral, bit, truth, size):
    offsets = torch.tensor([-size, size], dtype=DT)[:, None]
    shift = offsets * bit
    expected = offsets.sign() * truth
    actual = t.read(net, y + shift[..., None] * t.D) - neutral
    direct = t.expanded(y, shift, net.c["rms_norm_eps"])
    out = {
        "n": expected.numel(),
        "max_error": float((actual - direct).abs().max()),
        "disagreement": int((actual.sign() != direct.sign()).sum()),
    }
    for name, score in (("actual", actual), ("direct", direct), ("scalar", shift)):
        if not bool(torch.isfinite(score).all()):
            raise ArithmeticError("nonfinite score")
        signed = score * expected
        out[name + "_margin"] = float(signed.min())
        out[name + "_fail"] = int((signed <= 0).sum())
        out[name + "_zero"] = int((signed == 0).sum())
    return out


def identical_pairs(tail):
    return int((tail[::2] == tail[1::2]).flatten(1).all(1).sum())


def evaluate(seed):
    stack = k.t.make(seed)
    original = tuple(k.t.expand(cache, 2) for cache in stack.prev)
    train, _ = step(stack, original, torch.tensor([13, 14]))
    signs = k.u.SIGNS[k.CONFLICT, 0]
    rule = fit(train[0].tail[:, -1], signs)
    count = len(TOKENS)
    truth = signs.repeat(count)
    extra = torch.tensor(TOKENS).repeat_interleave(2)
    prev = tuple(k.t.expand(cache, len(extra)) for cache in stack.prev)
    prev, _ = step(stack, prev, extra)
    net = stack.nets[-1]
    rows = {}
    for lag in LAGS:
        ids = torch.full_like(extra, 5) if lag else torch.tensor([13, 14]).repeat(count)
        prev, y = step(stack, prev, ids)
        tail = prev[0].tail
        decoded, score, slot = recover(tail, lag, rule)
        if lag == 0:
            # Only the positive control receives this separate carried bit.
            control = decoded.clone()
        neutral = t.read(net, y)
        row = {
            "slot": slot,
            "in_tail": lag < tail.size(1),
            "pairs": count,
            "identical": identical_pairs(tail),
            "signal_n": len(truth),
            "signal_fail": int((decoded != truth).sum()),
            "signal_zero": int((score == 0).sum()),
            "signal_margin": float((truth * score).min()),
            "control_fail": int((control != truth).sum()),
        }
        for name, bit in (("tail", decoded), ("control", control)):
            row[name] = {
                label: assess(net, y, neutral, bit, truth, size)
                for label, size in BANDS.items()
            }
        rows[str(lag)] = row
    return {"rule": rule._asdict(), "tail_length": prev[0].tail.size(1), "lags": rows}


def summary(rows):
    result = {
        key: sum(row[key] for row in rows)
        for key in (
            "pairs",
            "identical",
            "signal_n",
            "signal_fail",
            "signal_zero",
            "control_fail",
        )
    }
    result["signal_margin"] = min(row["signal_margin"] for row in rows)
    for name in ("tail", "control"):
        result[name] = {
            band: t.reduce_rows([row[name][band] for row in rows]) for band in BANDS
        }
    return result


def main():
    seeds = {str(seed): evaluate(seed) for seed in SEEDS}
    return {
        "seeds": seeds,
        "summary": {
            str(lag): summary([s["lags"][str(lag)] for s in seeds.values()])
            for lag in LAGS
        },
        "bands": BANDS,
        "scope": "The known lag selects the updated tail slot, clamped to the oldest slot. Only the control carries a separate bit. Identical counts compare the full convolution tail, not the recurrent matrix.",
        "metrics": "Signed minima use the true input sign and t. Nonpositive margins fail. Direct uses the pre-edit dot product and squared norm. Scalar multiplies the recovered sign by t. Neutral is recomputed once per row and lag and shared by the sweep.",
    }


if __name__ == "__main__":
    k.t.setup()
    with torch.no_grad():
        print(json.dumps(main(), sort_keys=True, allow_nan=False))
