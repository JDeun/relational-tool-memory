"""GROUSE. Decode a past signal from the current layer-zero cache only."""

import json
from collections import Counter

import rtm_repair_memodaydory_kittiwake as k
import torch

SEEDS = tuple(range(1852101, 1852109))
LAGS = (0, 1, 2, 3, 4, 6, 8, 12)
TRAIN = tuple(range(16, 24))
TEST = tuple(range(24, 32))
FEATURES = ("tail", "state", "joint")
PENALTY = 1 / 10000


def features(cache):
    # Each adjacent pair shares its prefix. The features themselves are
    # unpaired at inference: the head only consumes one current cache row.
    tail = cache.tail.reshape(len(cache.tail) // 2, 2, -1)
    state = cache.state.reshape(len(cache.state) // 2, 2, -1)
    return {"tail": tail, "state": state, "joint": torch.cat((tail, state), -1)}


def stream(stack, prefixes):
    """Append one prefix token, either 13 or 14, then repeated neutral tokens."""
    net = stack.nets[0]
    embed = stack.ctx.net.w["model.embed_tokens.weight"]
    n = len(prefixes)
    cache = k.t.expand(stack.prev[0], 2 * n)
    calls = Counter()
    ids = torch.tensor(prefixes).repeat_interleave(2)
    cache, _, _ = k.g.project(net, cache, embed[ids], calls)
    signal = torch.tensor([13, 14]).repeat(n)
    neutral = torch.full_like(signal, 5)
    for lag in range(max(LAGS) + 1):
        word = neutral if lag else signal
        cache, _, _ = k.g.project(net, cache, embed[word], calls)
        if lag in LAGS:
            yield lag, features(cache)


def fit(x):
    """Ridge on training prefixes only. Labels are -1,+1 for each pair."""
    if x.ndim != 3 or x.shape[1] != 2 or not x.shape[0]:
        raise ValueError("expected nonempty [prefix, signal, feature] training set")
    mean = x.mean((0, 1))
    z = (x - mean).flatten(0, 1)
    # y has zero mean. Summing X' y pairwise keeps the exact zero when the
    # states coincide. No pair of held-out examples enters this calculation.
    rhs = (x[:, 1] - x[:, 0]).sum(0)
    gram = z.T @ z + PENALTY * torch.eye(z.shape[-1], dtype=x.dtype)
    weight = torch.linalg.solve(gram, rhs)
    return weight, -mean @ weight


def measure(x, head):
    weight, bias = head
    scores = x @ weight + bias
    truth = torch.tensor([-1, 1], dtype=x.dtype)
    signed = scores * truth
    correct = torch.where(scores < 0, -1, 1) == truth
    delta = x[:, 1] - x[:, 0]
    distance = delta.norm(dim=-1)
    if not bool(torch.isfinite(distance).all() and torch.isfinite(scores).all()):
        raise ArithmeticError("nonfinite readout")
    return {
        "rows": scores.numel(),
        "hits": int(correct.sum()),
        "negative_hits": int(correct[:, 0].sum()),
        "positive_hits": int(correct[:, 1].sum()),
        "pairs": len(x),
        "both": int(correct.all(-1).sum()),
        "identical": int((delta == 0).all(-1).sum()),
        "ties": int((scores == 0).sum()),
        "min_distance": float(distance.min()),
        "mean_distance": float(distance.mean()),
        "max_distance": float(distance.max()),
        "min_signed": float(signed.min()),
        "mean_signed": float(signed.mean()),
        "min_abs": float(scores.abs().min()),
    }


@torch.no_grad()
def audit(seed):
    stack = k.t.make(seed)
    heads, rows = {}, {}
    # Freeze every lag's three readouts before computing any test features.
    for lag, x in stream(stack, TRAIN):
        key = str(lag)
        heads[key] = {}
        rows[key] = {}
        for name, values in x.items():
            head = fit(values)
            heads[key][name] = head
            rows[key][name] = {
                "width": values.shape[-1],
                "train": measure(values, head),
            }
    for lag, x in stream(stack, TEST):
        key = str(lag)
        for name, values in x.items():
            rows[key][name]["test"] = measure(values, heads[key][name])
    return {"seed": seed, "lags": rows}


def combine(rows):
    counts = (
        "rows",
        "hits",
        "negative_hits",
        "positive_hits",
        "pairs",
        "both",
        "identical",
        "ties",
    )
    out = {name: sum(r[name] for r in rows) for name in counts}
    for key in ("min_distance", "min_signed", "min_abs"):
        out[key] = min(r[key] for r in rows)
    out["max_distance"] = max(r["max_distance"] for r in rows)
    for key, denom in (("mean_distance", "pairs"), ("mean_signed", "rows")):
        out[key] = sum(r[key] * r[denom] for r in rows) / out[denom]
    out["networks_perfect"] = sum(r["hits"] == r["rows"] for r in rows)
    out["networks_above_half"] = sum(2 * r["hits"] > r["rows"] for r in rows)
    return out


def evaluate():
    cases = [audit(seed) for seed in SEEDS]
    summary = {
        str(lag): {
            name: {
                split: combine([row["lags"][str(lag)][name][split] for row in cases])
                for split in ("train", "test")
            }
            for name in FEATURES
        }
        for lag in LAGS
    }
    return {
        "train_prefix": TRAIN,
        "test_prefix": TEST,
        "signal_order": [13, 14],
        "penalty": PENALTY,
        "cases": cases,
        "summary": summary,
    }


if __name__ == "__main__":
    k.t.setup()
    print(
        json.dumps(evaluate(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    )
