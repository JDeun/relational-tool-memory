"""PAINTEDFINCH. Select a topology from verified interventions."""

import json
import math
from statistics import median

import rtm_repair_memodaydory_ruddyduck as r
import torch
from rtm_repair_memodaydory_ruddyduck import D, p

SEEDS = range(36501001, 36501013)
MODES = (*r.MODES, "double")
PAIRS = r.PAIRS
MATCHES = [
    tuple(other for other in PAIRS if other == edge or not set(edge) & set(other))
    for edge in PAIRS[:3]
]
SIZES = (512, 2048)


def match(edge):
    return next(m for m in MATCHES if edge in m)


def draw(d, g, edge, mode):
    if mode != "double":
        return r.generate(d, g, edge, mode)
    err = torch.where(p.uniform(d.shape, g) < 0.75, 1.0, -1.0).double()
    for i, j in match(edge):
        c = p.uniform((len(d),), g) < 0.5
        err[c, j] = err[c, i]
    return d * err


def controls(n, g, edge, mode):
    request = p.sign((n, 4), g)
    prior = p.sign((n, 4), g)
    d = torch.where(p.uniform((n, 4), g) < 0.5, request, prior)
    return d, draw(d, g, edge, mode)


def two(a, edges, params):
    e = r.ROWS[:, None] * r.ROWS[None]
    pos = (1 + a * e) / 2
    mat = torch.ones(16, 16, dtype=D)
    for (i, j), s in zip(edges, params, strict=True):
        mat *= pos[:, :, i] * (
            (1 - s) * pos[:, :, j] + s * (e[:, :, i] == e[:, :, j]).double()
        )
    return mat


def actual(edge, mode):
    if mode == "double":
        return two(0.5, match(edge), (0.5, 0.5))
    return r.kernel(0.5, edge, *r.MODES[mode], global_fault=mode == "global")


def event(edge, mode):
    if mode in ("global", "none"):
        return mode
    if mode == "double":
        return "double" + str(MATCHES.index(match(edge)))
    return ("shared" if mode == "weak" else mode) + str(PAIRS.index(edge))


def candidates(d, y):
    errors = d * y
    mu = errors.mean(0)
    a = min(0.95, max(0.0, median(mu.tolist())))
    common = {}
    yield "none", 0, 1, r.kernel(a)
    for k, (i, j) in enumerate(PAIRS):
        cov = float((errors[:, i] * errors[:, j]).mean() - mu[i] * mu[j])
        s = max(0.0, cov / (1 - a * a))
        c = max(0.0, float((y[:, i] * y[:, j]).mean()))
        factor = max(1.0, (s + c) / 0.98)
        common[i, j] = min(0.98, s)
        yield "shared" + str(k), 1, 6, r.kernel(a, (i, j), min(0.98, s), 0.0)
        yield "copied" + str(k), 1, 6, r.kernel(a, (i, j), 0.0, min(0.98, c))
        yield "mixed" + str(k), 2, 6, r.kernel(a, (i, j), s / factor, c / factor)
    for k, edges in enumerate(MATCHES):
        yield "double" + str(k), 2, 3, two(a, edges, [common[edge] for edge in edges])
    yield (
        "global",
        1,
        1,
        (1 - sum(common.values()) / 6) * r.kernel(a)
        + sum(common.values()) / 6 * r.kernel(a, (0, 1), 1.0, global_fault=True),
    )


def fit(d, y):
    raw = (
        torch.bincount(r.encode(d) * 16 + r.encode(y), minlength=256)
        .view(16, 16)
        .double()
    )
    scores = []
    for name, df, count, matrix in candidates(d, y):
        loss = -float((raw * matrix.log()).sum())
        penalty = df * math.log(len(d)) / 2 + math.log(count)
        scores.append((loss + penalty, loss, name, matrix))
    selected = min(scores, key=lambda item: item[0])
    unconstrained = min(scores, key=lambda item: item[1])
    table = raw + 0.5
    models = {
        "learned": selected[3],
        "free": unconstrained[3],
        "one": r.kernel(**r.fit(d, y)),
        "marginal": r.kernel((d * y).mean(0).clamp(-0.95, 0.95)),
        "full": table / table.sum(1, keepdim=True),
    }
    for mat in models.values():
        assert torch.all(mat > 0) and torch.allclose(
            mat.sum(1), torch.ones(16, dtype=D), rtol=0, atol=1e-12
        )
    return selected[2], unconstrained[2], models


def trial(g, edge, mode):
    d, y = controls(max(SIZES), g, edge, mode)
    truth = actual(edge, mode)
    target = event(edge, mode)
    i, j = map(r.encode, controls(2048, g, edge, mode))
    result = {}
    for n in SIZES:
        selected, free, models = fit(d[:n], y[:n])
        result[str(n)] = {
            "target": target,
            "chosen": selected,
            "free": free,
            "nll": {k: -float(mat[i, j].log().mean()) for k, mat in models.items()},
            "tv": {
                k: float((mat - truth).abs().sum() / 32) for k, mat in models.items()
            },
        }
    return result


def wiring(seed, edge):
    g = torch.Generator().manual_seed(seed)
    return {"seed": seed, "test": {mode: trial(g, edge, mode) for mode in MODES}}


def study(seeds=SEEDS):
    wires = [wiring(s, PAIRS[i % 6]) for i, s in enumerate(seeds)]
    test = {}
    for n in map(str, SIZES):
        test[n] = {}
        for mode in MODES:
            rows = [w["test"][mode][n] for w in wires]
            result = {
                k: sum(v[k] == v["target"] for v in rows) for k in ("chosen", "free")
            }
            for key in ("nll", "tv"):
                result[key] = {
                    k: sum(v[key][k] for v in rows) / len(rows) for k in rows[0][key]
                }
            gains = [v["nll"]["one"] - v["nll"]["learned"] for v in rows]
            result["except"] = (sum(gains) - max(gains)) / (len(rows) - 1)
            test[n][mode] = result
    passed = all(
        v["chosen"] >= 11
        for tab in test.values()
        for k, v in tab.items()
        if k != "weak"
    )
    return {
        "wires": wires,
        "test": test,
        "passed": passed
        and test["2048"]["weak"]["chosen"] >= 9
        and all(
            tab[k]["except"] > 0 for tab in test.values() for k in ("global", "double")
        ),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
