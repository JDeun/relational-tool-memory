"""AUK. Learn which temporary Dory read to edit for a two-channel tool."""

import json
from collections import Counter
from fractions import Fraction
from math import comb
from typing import NamedTuple

import rtm_repair_memodaydory_gaur as a
import torch

t = a.t
g = a.g
DT = t.DT
SITES = (0, 2, 4)
SEEDS = (1833101, 1833102, 1833103)
QUERIES = ("now", "later")
N = 192
SIGNS = torch.tensor([[-1, -1], [-1, 1], [1, -1], [1, 1]], dtype=DT)


def theory(n=8):
    """Count agreements, conditional on each possible hidden channel.

    Given A, agreement with A has rate 7/8. B is fair independently of both
    the outcome and the noise, so agreement with B is an independent fair bit.
    Conditional on B the two counts are interchanged.
    """
    mass = Fraction()
    tie = Fraction()
    conflict = Fraction()
    for i in range(n + 1):
        for j in range(n + 1):
            common = Fraction(comb(n, i) * comb(n, j), 2 * 8**n * 2**n)
            pa, pb = common * 7**i, common * 7**j
            if pa / pb != Fraction(7) ** (i - j):
                raise ArithmeticError("posterior odds")
            mass += pa + pb
            if i == j:
                tie += pa + pb
            conflict += pa if i >= j else pb
    if mass != 1:
        raise ArithmeticError("unnormalized channel distribution")
    return {
        "tie": str(tie),
        "conflict": str(conflict),
        "all": str((1 + conflict) / 2),
    }


def relation(signals, outcomes):
    return (signals * outcomes[..., None]).mean(dim=1)


def tools(rng, n):
    # Generate a whole block at a time. Held-out tools are generated after fit.
    channel = torch.randint(2, (n,), generator=rng)
    signals = torch.randint(2, (n, 8, 2), generator=rng).to(DT) * 2 - 1
    truth = signals[torch.arange(n), :, channel]
    flip = torch.randint(8, (n, 8), generator=rng) == 0
    record = relation(signals, torch.where(flip, -truth, truth))
    return record, SIGNS.T[channel]


def strong(record):
    return ((record[:, 0] - record[:, 1]).abs() >= 0.5).long()


def channel_rule(record):
    return SIGNS.T[(record[:, 0] < record[:, 1]).long()]


def read(stack, record, site=None, direct=False):
    """Return [time, tool, signal combination, feature] without sharing answers."""
    if site is not None and site not in SITES:
        raise ValueError("invalid site")
    n = len(record)
    effect = torch.zeros((n, 4, 2), dtype=DT)
    effect[:, 0] = record
    effect = effect.repeat_interleave(4, dim=0)
    prev = [t.expand(p, 4 * n) for p in stack.prev]
    kind = "direct" if direct else "matrix"
    rows = []
    count = Counter()
    for tick, ids in enumerate(
        (torch.arange(8, 12).repeat(n), torch.full((4 * n,), 3))
    ):
        x = stack.ctx.net.w["model.embed_tokens.weight"][ids]
        for j, h in enumerate(SITES):
            net = stack.nets[j]
            prev[j], u, q = g.project(net, prev[j], x, count)
            delta = effect if tick == 0 and site == h else None
            x = g.emit(net, h, x, u, q, prev[j].state, count, delta, kind)
        rows.append(x.reshape(n, 4, -1))
    return torch.stack(rows)


def interactions(clean, record):
    r = record[None, :, None, :].expand(*clean.shape[:-1], 2)
    cross = (clean[..., None] * r[..., None, :]).flatten(-2)
    return torch.cat((clean, r, cross), dim=-1)


class Linear(NamedTuple):
    slope: torch.Tensor
    bias: torch.Tensor


def fit(x, y):
    """Separate centered ridge fit for one horizon, penalize only slopes."""
    x = x.flatten(0, 1)
    y = y.flatten()
    mx, my = x.mean(dim=0), y.mean()
    z = x - mx
    w = torch.linalg.solve(z.T @ z + torch.eye(z.shape[1], dtype=DT), z.T @ (y - my))
    return Linear(w, my - mx @ w)


def scores(model, x):
    return x @ model.slope + model.bias


def labels(raw):
    if not bool(torch.isfinite(raw).all()):
        raise ArithmeticError("nonfinite prediction")
    return torch.where(raw < 0, -1, 1)


def choose(features, y, groups):
    # Accumulate held-out hits by horizon, strength and candidate site.
    counts = torch.zeros((2, 2, len(SITES)), dtype=torch.long)
    folds = torch.arange(len(groups)) % 3
    for k in range(3):
        valid = folds == k
        for j, site in enumerate(SITES):
            for i, x in enumerate(features[site]):
                pred = labels(scores(fit(x[~valid], y[~valid]), x[valid]))
                hits = (pred == y[valid]).sum(-1)
                counts[i, :, j].index_add_(0, groups[valid], hits)
    return counts, torch.tensor(SITES)[counts.argmax(-1)]


class Fitted(NamedTuple):
    counts: torch.Tensor
    route: torch.Tensor
    heads: dict


def train(stack, record, y):
    x = {site: read(stack, record, site) for site in SITES}
    counts, route = choose(x, y, strong(record))
    x["base"] = read(stack, record)
    x["output"] = interactions(x["base"], record)
    heads = {key: [fit(z, y) for z in pair] for key, pair in x.items()}
    return Fitted(counts, route, heads)


def apply(models, pair):
    return torch.stack([scores(m, x) for m, x in zip(models, pair, strict=True)])


def route_scores(by_site, selected):
    # selected is [time, tool], independent of the current signals.
    z = torch.stack([by_site[h] for h in SITES], dim=2)
    index = (selected // 2)[..., None, None].expand(*selected.shape, 1, z.shape[-1])
    return z.gather(2, index).squeeze(2)


def predict(stack, record, model):
    clean = read(stack, record)
    selected = model.route[:, strong(record)]
    pred = {
        "base": labels(apply(model.heads["base"], clean)),
        "output": labels(apply(model.heads["output"], interactions(clean, record))),
        "channel": channel_rule(record).expand(2, -1, -1),
    }
    paths = {name: {} for name in ("selected", "exact", "removed", "swapped")}
    err = {}
    for h in SITES:
        internal = read(stack, record, h)
        direct = read(stack, record, h, direct=True)
        swapped = read(stack, record.flip(-1), h)
        for key, value in zip(paths, (internal, direct, clean, swapped), strict=True):
            paths[key][h] = apply(model.heads[h], value)
        pred[f"fixed_{h}"] = labels(paths["selected"][h])
        err[f"site_{h}"] = float((internal - direct).abs().max())
    routed = {k: route_scores(v, selected) for k, v in paths.items()}
    err["readout"] = float((routed["selected"] - routed["exact"]).abs().max())
    if not all(value <= a.TOL for value in err.values()):
        raise ArithmeticError("temporary edit and exact direct path disagree")
    pred.update({k: labels(v) for k, v in routed.items()})
    return pred, selected, err


def compare(hits, control):
    # Same tool contributes all its signal combinations and horizons on removal.
    delta = (hits.long() - control.long()).sum(-1)
    return {
        "hits": int(control.sum()),
        "fixed_by_selected": int((hits & ~control).sum()),
        "lost_by_selected": int((control & ~hits).sum()),
        "min_leaving_one_tool_out": int(delta.sum() - delta.max()),
    }


def evaluate_answers(pred, answer):
    hits = {key: x == answer for key, x in pred.items()}
    conflict = SIGNS[:, 0] != SIGNS[:, 1]
    summary = {}
    for name, mask in {
        "all": torch.ones_like(conflict),
        "agree": ~conflict,
        "conflict": conflict,
    }.items():
        groups = {}
        for key, z in hits.items():
            h = z[:, :, mask]
            groups[key] = {
                "now": h[0],
                "later": h[1],
                "both": h.all(dim=0),
                "pooled": h.transpose(0, 1).flatten(1),
            }
        summary[name] = {
            item: {
                "total": ref.numel(),
                "hits": int(ref.sum()),
                "controls": {
                    key: compare(ref, result[item])
                    for key, result in groups.items()
                    if key != "selected"
                },
            }
            for item, ref in groups["selected"].items()
        }
    return summary


@torch.no_grad()
def audit(seed):
    stack = t.make(seed)
    rng = torch.Generator().manual_seed(seed + 100)
    model = train(stack, *tools(rng, N))
    record, answer = tools(rng, N)
    pred, selected, err = predict(stack, record, model)
    return {
        "seed": seed,
        "validation": model.counts.tolist(),
        "route": model.route.tolist(),
        "tools_by_strength": torch.bincount(strong(record), minlength=2).tolist(),
        "tools_by_site": [[int((r == h).sum()) for h in SITES] for r in selected],
        "max_abs": err,
        "selected_vs_exact_disagreements": int(
            (pred["selected"] != pred["exact"]).sum()
        ),
        "scores": evaluate_answers(pred, answer),
    }


def evaluate():
    return {
        "theory": theory(),
        "sites": SITES,
        "queries": QUERIES,
        "strength": ["weak", "strong"],
        "tools_per_split": N,
        "tolerance": a.TOL,
        "cases": [audit(seed) for seed in SEEDS],
    }


if __name__ == "__main__":
    t.setup()
    print(
        json.dumps(evaluate(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    )
