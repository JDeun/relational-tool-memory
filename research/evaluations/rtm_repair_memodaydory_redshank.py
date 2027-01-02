"""REDSHANK. Reweight observed conflict cells within each training fold."""

import json
from fractions import Fraction

import rtm_repair_memodaydory_dunlin as d
import torch

k = d.k
u = k.u
SEEDS = tuple(range(1840101, 1840113))
ARMS = ("original", "balanced")
CONTROLS = ("channel", "exact", "output")


def count_a(pairs, source):
    disagree = pairs[..., 0] != pairs[..., 1]
    return (disagree & (pairs[..., 0] == source)).sum(-1)


def balanced(counts):
    # Both conflicting sign combinations occur once per training tool.
    # Frequencies per support count thus coincide for the two combinations.
    if (
        counts.ndim != 1
        or not len(counts)
        or not bool(((counts >= 0) & (counts <= 5)).all())
    ):
        raise ValueError("expected nonempty counts from 0 to 5")
    freq = torch.bincount(counts, minlength=6)
    mass = len(counts) / int(freq.count_nonzero())
    w = mass / freq[counts].to(k.DT)
    return w[:, None].expand(-1, 2), {
        "tools": freq.tolist(),
        "absent": (freq == 0).nonzero().flatten().tolist(),
    }


def ridge(x, y, weights):
    """Minimize weighted squared error plus squared slope, free intercept."""
    if x.shape[:2] != y.shape or weights.shape != y.shape:
        raise ValueError("one weight per observed signal pair")
    x, y, w = x.flatten(0, 1), y.flatten(), weights.flatten()
    if not bool((w > 0).all()) or abs(float(w.sum()) - len(w)) > 1e-10:
        raise ValueError("training mass must equal original row count")
    mx = (w @ x) / w.sum()
    my = (w @ y) / w.sum()
    z = x - mx
    gram = z.T @ (w[:, None] * z) + torch.eye(z.shape[1], dtype=k.DT)
    slope = torch.linalg.solve(gram, z.T @ (w * (y - my)))
    return u.Linear(slope, my - mx @ slope)


def choose(features, y, counts):
    scores = torch.zeros((2, len(k.SITES)), dtype=torch.long)
    folds = torch.arange(len(y)) % 3
    groups = []
    for i in range(3):
        valid = folds == i
        weight, info = balanced(counts[~valid])
        groups.append(info)
        for j, h in enumerate(k.SITES):
            for t, x in enumerate(features[h]):
                head = ridge(x[~valid], y[~valid], weight)
                hits = u.labels(u.scores(head, x[valid])) == y[valid]
                scores[t, j] += hits.sum()
    return scores, [k.SITES[j] for j in scores.argmax(-1).tolist()], groups


def train_balanced(stack, original, pairs, source, y):
    # Keys use only the public inputs. Reuse the ordinary readout for agreeing
    # signals; train all conflict heads with the same fold-local balancing.
    keys = original.keys
    w = k.weights(pairs, source)
    counts = count_a(pairs, source)
    target = y[:, k.CONFLICT]
    x, early = {}, {}
    for h in k.SITES:
        first = k.drive(stack, 0, h, keys[0, h], w)
        last = k.drive(stack, 1, h, keys[1, h], w)
        x[h] = torch.stack((first.hidden[0], last.hidden[1]))
        early[h] = first.hidden[1]
    validation, route, groups = choose(x, target, counts)
    weights, info = balanced(counts)
    x["early"] = torch.stack((x[route[0]][0], early[route[1]]))
    clean = original.clean.expand(-1, len(w), -1, -1)
    x["output"] = u.interactions(clean[:, :, k.CONFLICT], w)
    heads = {
        key: [ridge(z, target, weights) for z in values] for key, values in x.items()
    }
    heads["base"] = original.heads["base"]
    model = original._replace(counts=validation, route=route, heads=heads)
    return model, {"all": info, "fold_training": groups}


def predict(stack, model, support):
    selected = k.selected(stack, model, support)
    pred, delta = k.predict(stack, model, selected)
    if any(
        x.shape != (2, 6, 4) or not bool((x.abs() == 1).all()) for x in pred.values()
    ):
        raise ArithmeticError("invalid support")
    majority = u.SIGNS.T[(torch.arange(6) < 3).long()].expand(2, -1, -1)
    if not torch.equal(pred["channel"], majority):
        raise ArithmeticError("channel rule mismatch")
    return pred, {
        "route": model.route,
        "validation": model.counts.tolist(),
        "vs_exact": delta,
        "channel_cells": d.differences(pred["selected"], majority)["cells"],
        "mismatch": {
            key: int((value != pred["selected"]).sum())
            for key, value in pred.items()
            if key != "selected"
        },
    }


def rates(pred):
    # Score only after all predictions are made. Compute joint probabilities
    # with the same hidden channel across both horizons and all combinations.
    return {
        str(rate): {
            key: value["accuracy"] for key, value in d.expectations(pred, rate).items()
        }
        for rate in d.RATES
    }


@torch.no_grad()
def audit(seed):
    stack = k.t.make(seed)
    rng = torch.Generator().manual_seed(seed + 100)
    data = k.probes(rng, k.N)
    original = k.train(stack, *data)
    adjusted, info = train_balanced(stack, original, *data)
    support = d.support()
    p0, a0 = predict(stack, original, support)
    p1, a1 = predict(stack, adjusted, support)
    if not torch.equal(p0["channel"], p1["channel"]):
        raise ArithmeticError("different controls")
    result = {"seed": seed, "groups": info, "original": a0, "balanced": a1}
    scores = {}
    for arm, pred in zip(ARMS, (p0, p1), strict=True):
        scores[arm] = rates(pred)
        result[arm]["accuracy"] = {r: row["selected"] for r, row in scores[arm].items()}
    return result, scores


def summarize(runs):
    cases = [row for row, _ in runs]
    result = {}
    for arm in ARMS:
        keys = runs[0][1][arm][str(d.RATES[0])]
        means = {}
        for rate in map(str, d.RATES):
            means[rate] = {}
            for key in keys:
                values = [scores[arm][rate][key] for _, scores in runs]
                means[rate][key] = {
                    q: str(sum(Fraction(v[q]) for v in values) / len(values))
                    for q in d.SIZES
                }
        cells = [row[arm]["mismatch"]["channel"] for row in cases]
        result[arm] = {
            "mismatches": sum(cells),
            "networks_affected": sum(n > 0 for n in cells),
            "mean_accuracy": means,
        }
    a, b = result["original"], result["balanced"]
    improved = b["mismatches"] < a["mismatches"]
    changes = {}
    for rate, row in b["mean_accuracy"].items():
        changes[rate] = {
            q: str(
                Fraction(row["selected"][q])
                - Fraction(a["mean_accuracy"][rate]["selected"][q])
            )
            for q in d.SIZES
        }
        improved &= all(Fraction(changes[rate][q]) > 0 for q in ("pooled", "both"))
    direct = all(
        Fraction(row["selected"]["pooled"]) > Fraction(row[key]["pooled"])
        for row in b["mean_accuracy"].values()
        for key in CONTROLS
    )
    return {
        "arms": result,
        "change": changes,
        "balanced_improved": improved,
        "balanced_strictly_above_controls_pooled": direct,
    }


def evaluate():
    runs = [audit(seed) for seed in SEEDS]
    return {
        "summary": summarize(runs),
        "cases": [row for row, _ in runs],
        "queries": u.QUERIES,
        "sites": k.SITES,
        "cell_axes": ["query_index", "count", "sign_index"],
        "current_signs": u.SIGNS.long().tolist(),
    }


if __name__ == "__main__":
    k.t.setup()
    print(
        json.dumps(evaluate(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    )
