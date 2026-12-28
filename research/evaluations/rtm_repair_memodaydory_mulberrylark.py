"""Fit positive joint memories with selected or full pair margins."""

import json
from itertools import combinations

import numpy as np
import rtm_repair_memodaydory_bluecorvid as a
import rtm_repair_memodaydory_tawnycrake as t

SEEDS = range(91901001, 91901013)
S = t.f.S
EDGES = list(combinations(range(4), 2))
TREES = np.array([[EDGES.index(p) for p in g] for g in a.trees()])
I, J = np.array(EDGES).T
PRODUCT = S[:, I] * S[:, J]
FEATURES = np.column_stack((S, PRODUCT))
SAME = np.array(
    [
        ((S[:, None, i] == S[None, :, i]) & (S[:, None, j] == S[None, :, j])).astype(
            float
        )
        for i, j in EDGES
    ]
)


def parts(mom):
    mu = mom[:4]
    single = (1 + mu * S) / 2
    pair = (1 + mu[I] * S[:, I] + mu[J] * S[:, J] + mom[4:] * PRODUCT) / 4
    return single, pair


def recover(mu, edges, values):
    p = np.prod((1 + mu * S) / 2, 1)
    for edge, val in zip(edges, values, strict=True):
        i, j = EDGES[edge]
        p *= (1 + mu[i] * S[:, i] + mu[j] * S[:, j] + val * PRODUCT[:, edge]) / (
            (1 + mu[i] * S[:, i]) * (1 + mu[j] * S[:, j])
        )
    return p


def project(mom):
    _, pair = parts(mom)
    q = np.ones(16) / 16
    for _ in range(24):
        for ix in range(6):
            q *= pair[:, ix] / (SAME[ix] @ q)
    return q


def approximations(p):
    mom = p @ FEATURES
    single, pair = parts(mom)
    ratio = pair / (single[:, I] * single[:, J])
    info = p @ np.log(ratio)
    idx = int(info[TREES].sum(1).round(13).argmax())
    edges = TREES[idx]
    tree = recover(mom[:4], edges, mom[4:][edges])
    return {
        "marginal": single.prod(1),
        "tree": tree,
        "pair": project(mom),
        "exact": p,
    }, idx


def check(p):
    tables, idx = approximations(p)
    q = tables["tree"]
    edge = TREES[idx]
    single = ((S[:, None, :] == S[None, :, :]) * p[None, :, None]).sum(1)
    direct = single.prod(1)
    for j in edge:
        direct *= SAME[j] @ p / (single[:, I[j]] * single[:, J[j]])
    assert abs(q - direct).max() < 1.0e-12
    out = {}
    for name, x in tables.items():
        assert x.min() > 0 and abs(x.sum() - 1) < 1e-12
        out[name] = [
            float(abs(x - p).sum() / 2),
            float(p @ np.log(p / x)),
            float(abs((x - p) @ FEATURES).max()),
        ]
    assert out["tree"][1] <= out["marginal"][1] + 1e-12
    return {"index": idx, "metrics": out}


def trial(seed):
    rng = np.random.default_rng(seed)
    m, rho = t.train(rng)
    k = t.f.kernel(rho)
    wires = t.f.links(rng)
    out = []
    for i, j in t.PATHS:
        v, g, r = t.past(rng, wires, i, j)
        w = t.s.trust(m, k, t.execute(v, r, r.j), g)
        out.append(check(t.s.table(k, w)))
    return out


def study(seeds=SEEDS):
    return [trial(i) for i in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
