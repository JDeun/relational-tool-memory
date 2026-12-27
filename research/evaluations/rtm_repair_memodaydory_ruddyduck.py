"""RUDDYDUCK. Infer a shared fault or raw copy from verified equipment states."""

import json
from itertools import combinations, product
from statistics import median

import rtm_repair_memodaydory_parrotfinch as p
import torch
from rtm_repair_memodaydory_parrotfinch import D

SEEDS = range(36301001, 36301013)
PAIRS = list(combinations(range(4), 2))
ROWS = torch.tensor(list(product((-1, 1), repeat=4)), dtype=D)
IDS = torch.tensor([8, 4, 2, 1])
MODES = {
    "none": (0.0, 0.0),
    "shared": (0.625, 0.0),
    "copied": (0.0, 0.625),
    "mixed": (0.375, 0.375),
    "weak": (0.125, 0.0),
    "global": (0.5, 0.0),
}


def encode(x):
    return (x > 0).long() @ IDS


def generate(d, g, pair, mode, a=0.5):
    i, j = pair
    s, c = MODES[mode]
    e = torch.where(p.uniform(d.shape, g) < (1 + a) / 2, 1.0, -1.0).double()
    flag = p.uniform((len(d),), g)
    if mode == "global":
        e[flag < s] = e[flag < s, :1].expand(-1, 4)
    else:
        e[flag < s, j] = e[flag < s, i]
    y = e * d
    mask = (flag >= s) & (flag < s + c)
    y[mask, j] = y[mask, i]
    return y


def controls(n, g, pair, mode):
    request = p.sign((n, 4), g)
    prior = p.sign((n, 4), g)
    actual = torch.where(p.uniform((n, 4), g) < 0.5, request, prior)
    return request, actual, generate(actual, g, pair, mode)


def kernel(a, edge=None, s=0.0, c=0.0, global_fault=False):
    errors = ROWS[:, None] * ROWS[None]
    normal = (1 + a * errors) / 2
    distribution = normal.prod(-1)
    if edge is None:
        return distribution
    i, j = edge
    if global_fault:
        tied = (errors == errors[:, :, :1]).all(-1)
        return (1 - s) * distribution + s * tied * normal[:, :, 0]
    parents = normal[:, :, [k for k in range(4) if k != j]].prod(-1)
    common = errors[:, :, i] == errors[:, :, j]
    copied = ROWS[None, :, i] == ROWS[None, :, j]
    return (1 - s - c) * distribution + parents * (
        s * common.double() + c * copied.double()
    )


def fit(d, y):
    err = d * y
    mu = err.mean(0)
    a = min(0.95, max(0.0, median(mu.tolist())))
    candidates = []
    for i, j in PAIRS:
        cov = float((err[:, i] * err[:, j]).mean() - mu[i] * mu[j])
        c = float((y[:, i] * y[:, j]).mean())
        candidates.append((max(cov, c), cov, c))
    edge = max(range(len(PAIRS)), key=lambda k: candidates[k][0])
    strength, cov, copy = candidates[edge]
    key = PAIRS[edge] if strength > 0.18 else None
    s = cov / (1 - a * a) if cov > 0.10 and key else 0.0
    c = copy if copy > 0.10 and key else 0.0
    scale = max(1.0, (s + c) / 0.98)
    return {"a": a, "edge": key, "s": s / scale, "c": c / scale}


def train(g, pair, mode, n=512):
    request, d, y = controls(n, g, pair, mode)
    params = fit(d, y)
    naive = fit(request, y)
    mean = (d * y).mean(0).clamp(-0.95, 0.95)
    table = (
        torch.bincount(16 * encode(d) + encode(y), minlength=256)
        .reshape(16, 16)
        .double()
        + 0.5
    )
    kernels = {
        "found": kernel(**params),
        "requested": kernel(**naive),
        "marginal": kernel(mean),
        "full": table / table.sum(1, keepdim=True),
    }
    for v in kernels.values():
        assert bool((v > 0).all()) and torch.allclose(
            v.sum(1), torch.ones(16, dtype=D), rtol=0, atol=1e-12
        )
    return params, kernels


def test(g, pair, mode):
    params, kernels = train(g, pair, mode)
    truth = kernel(0.5, pair, *MODES[mode], global_fault=mode == "global")
    _, d, y = controls(1024, g, pair, mode)
    i = encode(d)
    j = encode(y)
    hit = params["edge"] == (pair if mode != "none" else None) and mode != "global"
    return {
        "fit": params,
        "hit": hit,
        "nll": {k: float(-v[i, j].log().mean()) for k, v in kernels.items()},
        "tv": {k: float((truth - v).abs().sum() / 32) for k, v in kernels.items()},
    }


def wiring(seed, pair):
    g = torch.Generator().manual_seed(seed)
    return {"seed": seed, "edge": pair, "test": {m: test(g, pair, m) for m in MODES}}


def study(seeds=SEEDS):
    wires = [wiring(s, PAIRS[i % 6]) for i, s in enumerate(seeds)]
    test = {}
    for mode in MODES:
        items = [v["test"][mode] for v in wires]
        row = {
            "hits": sum(v["hit"] for v in items),
            "links": sum(v["fit"]["edge"] is not None for v in items),
        }
        for metric in ("tv", "nll"):
            row[metric] = {
                k: sum(v[metric][k] for v in items) / len(items)
                for k in items[0][metric]
            }
        margins = {}
        for key in ("requested", "marginal", "full"):
            delta = [r["nll"][key] - r["nll"]["found"] for r in items]
            margins[key] = (sum(delta) - max(delta)) / (len(delta) - 1)
        row["except"] = margins
        test[mode] = row
    strong = ("shared", "copied", "mixed")
    return {
        "wires": wires,
        "test": test,
        "passed": all(test[k]["hits"] >= 11 for k in ("none", *strong))
        and all(min(test[k]["except"].values()) > 0 for k in strong),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
