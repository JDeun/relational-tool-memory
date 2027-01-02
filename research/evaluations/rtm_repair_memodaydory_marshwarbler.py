"""Recalibrate transfer with disjoint unlabelled devices from the destination."""

import json
from random import Random

import numpy as np
import rtm_repair_memodaydory_peachfinch as p
import rtm_repair_memodaydory_willowgrouse as w

SEEDS = range(46501001, 46501004)
N = (0, 4, 16, 64)


def posterior(a, models, weights):
    ll = np.log(weights) + np.log(a @ np.array(models).reshape(len(models), 16).T).sum(
        0
    )
    return w.unit(np.exp(ll - ll.max()))


def adapt(law, a):
    models = [law, w.UNIFORM, *w.PERMS]
    gate = posterior(a, models[:2], [0.5, 0.5])
    pool = posterior(a, models, [1 / 3, 1 / 3] + [1 / 72] * 24)
    fit = w.em(a).reshape(4, 4) if len(a) else w.UNIFORM
    return {
        "ignore": w.UNIFORM,
        "fixed": law,
        "gate": np.einsum("i,ijk->jk", gate, models[:2]),
        "pool": np.einsum("i,ijk->jk", pool, models),
        "fit": fit,
    }, [float(gate[0]), float(pool[0]), float(pool[1])]


def trial(seed):
    rng = Random(seed)
    law = w.learn(rng)["em"]
    old = [w.evidence(w.logs(rng, [i] * 16, 64)) for i in w.K]
    ref = [p.predictions(p.transfer(q, w.UNIFORM))[0] for q in old]
    results = {}
    memo = {}

    def evaluate(l):
        tag = l.tobytes()
        if tag not in memo:
            memo[tag] = np.array(
                [p.scores(p.transfer(q, l), b) for q, b in zip(old, ref, strict=True)]
            )
        return memo[tag]

    for env, truth in p.LAWS.items():
        x, y = w.paired(rng, 64, mode=env)
        a = w.features(w.evidence(x), w.evidence(y))
        runs = []
        for n in N:
            laws, weights = adapt(law, a[:n])
            metrics = {
                k: np.einsum("ij,ijm->m", truth, evaluate(l)).tolist()
                for k, l in laws.items()
            }
            assert all(
                abs(v[0] - metrics["ignore"][0] - v[3] + v[4]) < 1e-9
                for v in metrics.values()
            )
            runs.append({"devices": n, "weights": weights, "metrics": metrics})
        results[env] = runs
    deleted = {
        k: [
            [
                sum(
                    results[e][j]["metrics"][k][0] - results[e][j]["metrics"][base][0]
                    for e in p.LAWS
                    if e != held
                )
                / 3
                for held in p.LAWS
                for base in ("ignore", "fixed")
            ]
            for j in range(len(N))
        ]
        for k in ("pool", "fit", "gate")
    }
    return {"seed": seed, "rows": results, "deleted": deleted}


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
