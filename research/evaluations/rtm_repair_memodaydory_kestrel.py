"""KESTREL. Separate orientation and common offset failures after distractors."""

import json
from collections import Counter
from typing import NamedTuple

import rtm_repair_memodaydory_grouse as g
import torch

k = g.k
SEEDS = tuple(range(1854101, 1854109))
LAGS = (3, 6, 12, 18)
COPIES = 16
METHODS = ("linear", "paired", "quadratic")


def tokens(prefixes, seed, copies=COPIES, length=18, alphabet=tuple(range(12))):
    """Adjacent rows share only an added prefix token and distractor sequence."""
    rng = torch.Generator().manual_seed(seed)
    size = len(prefixes) * copies
    suffix = torch.tensor(alphabet)[
        torch.randint(len(alphabet), (size, length), generator=rng)
    ]
    prefix = torch.tensor(prefixes).repeat_interleave(2 * copies)
    signs = torch.tensor([13, 14]).repeat(size)
    return torch.cat(
        (prefix[:, None], signs[:, None], suffix.repeat_interleave(2, 0)), dim=1
    )


def stream(stack, ids, lags=LAGS):
    """Yield lag and full current cache. Rows need not come in pairs."""
    if ids.ndim != 2 or not len(ids) or min(lags) < 0 or max(lags) + 2 > ids.shape[1]:
        raise ValueError("prefix, signal and enough subsequent tokens required")
    net = stack.nets[0]
    embed = stack.ctx.net.w["model.embed_tokens.weight"]
    cache = k.t.expand(stack.prev[0], len(ids))
    calls = Counter()
    for pos, word in enumerate(ids.T):
        cache, _, _ = k.g.project(net, cache, embed[word], calls)
        if pos - 1 in lags:
            yield pos - 1, cache


def expand(x, method):
    if method in ("linear", "paired"):
        return x
    if method != "quadratic":
        raise ValueError("unknown readout")
    d = x.size(-1)
    i, j = torch.triu_indices(d, d, offset=1)
    return torch.cat((x, x.square(), x[..., i] * x[..., j]), dim=-1)


class Head(NamedTuple):
    method: str
    slope: torch.Tensor
    bias: torch.Tensor


def fit(x, method):
    """Only the training slope sees paired differences. All biases are global."""
    z = expand(x, method)
    if method == "paired":
        half = (z[:, 1] - z[:, 0]) / 2
        slope, _ = g.fit(torch.stack((-half, half), dim=1))
        bias = -(z.mean((0, 1)) @ slope)
    else:
        slope, bias = g.fit(z)
    return Head(method, slope, bias)


def score_row(x, head):
    if x.ndim != 1:
        raise ValueError("readout must receive a single row")
    return expand(x, head.method) @ head.slope + head.bias


def predict(x, head):
    """Batch independent one-row computations without cross-example features."""
    return torch.vmap(lambda row: score_row(row, head))(x)


def stats(scores):
    """Post-scoring diagnosis. The negative sign must score strictly below zero."""
    if (
        scores.ndim != 2
        or scores.size(1) != 2
        or not bool(torch.isfinite(scores).all())
    ):
        raise ValueError("expected finite paired scores")
    negative, positive = scores.unbind(1)
    neg_hit = negative < 0
    pos_hit = positive >= 0
    both = neg_hit & pos_hit
    d = (positive - negative) / 2
    m = (positive + negative) / 2
    # Exact comparisons on the original scores avoid cancellation at a boundary.
    oriented = positive > negative
    bad_direction = ~oriented
    bad_center = oriented & ~both
    if bool((both & bad_direction).any()):
        raise ArithmeticError("invalid oriented pair")
    return {
        "rows": scores.numel(),
        "pairs": len(scores),
        "hits": int(neg_hit.sum() + pos_hit.sum()),
        "negative_hits": int(neg_hit.sum()),
        "positive_hits": int(pos_hit.sum()),
        "both": int(both.sum()),
        "ties": int((scores == 0).sum()),
        "bad_direction": int(bad_direction.sum()),
        "bad_center": int(bad_center.sum()),
        "center_low": int((bad_center & ~pos_hit).sum()),
        "center_high": int((bad_center & ~neg_hit).sum()),
        "rounded_rule_diff": int((((d > 0) & (m >= -d) & (m < d)) != both).sum()),
        "min_d": float(d.min()),
        "max_d": float(d.max()),
        "mean_d": float(d.mean()),
        "mean_abs_m": float(m.abs().mean()),
    }


def combine(rows):
    totals = (
        "rows",
        "pairs",
        "hits",
        "negative_hits",
        "positive_hits",
        "both",
        "ties",
        "bad_direction",
        "bad_center",
        "center_low",
        "center_high",
        "rounded_rule_diff",
    )
    out = {key: sum(row[key] for row in rows) for key in totals}
    out["min_d"] = min(row["min_d"] for row in rows)
    out["max_d"] = max(row["max_d"] for row in rows)
    for key in ("mean_d", "mean_abs_m"):
        out[key] = sum(row["pairs"] * row[key] for row in rows) / out["pairs"]
    out["networks_above_half"] = sum(row["hits"] * 2 > row["rows"] for row in rows)
    out["networks_perfect"] = sum(row["hits"] == row["rows"] for row in rows)
    return out


@torch.no_grad()
def audit(seed):
    stack = k.t.make(seed)
    heads, rows = {}, {}
    for lag, cache in stream(stack, tokens(g.TRAIN, seed + 100)):
        x = cache.state.flatten(1)
        rows[str(lag)] = {}
        for method in METHODS:
            head = fit(x.reshape(-1, 2, x.size(1)), method)
            heads[lag, method] = head
            rows[str(lag)][method] = {
                "width": len(head.slope),
                "train": stats(predict(x, head).reshape(-1, 2)),
            }
    # The two signals go through separate forward passes. Pair scores after
    # both sets of decisions have been computed from the frozen heads.
    ids = tokens(g.TEST, seed + 200)
    scores = {}
    for branch in (0, 1):
        for lag, cache in stream(stack, ids[branch::2]):
            x = cache.state.flatten(1)
            for method in METHODS:
                scores[branch, lag, method] = predict(x, heads[lag, method])
    for lag in LAGS:
        for method in METHODS:
            pair = torch.stack([scores[j, lag, method] for j in (0, 1)], dim=1)
            rows[str(lag)][method]["test"] = stats(pair)
    return {"seed": seed, "lags": rows}


def evaluate():
    cases = [audit(seed) for seed in SEEDS]
    summary = {
        str(lag): {
            method: {
                split: combine([row["lags"][str(lag)][method][split] for row in cases])
                for split in ("train", "test")
            }
            for method in METHODS
        }
        for lag in LAGS
    }
    return {
        "train_prefix": g.TRAIN,
        "test_prefix": g.TEST,
        "signal_order": [13, 14],
        "penalty": g.PENALTY,
        "sequences_per_prefix": COPIES,
        "cases": cases,
        "summary": summary,
    }


if __name__ == "__main__":
    k.t.setup()
    print(
        json.dumps(evaluate(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    )
