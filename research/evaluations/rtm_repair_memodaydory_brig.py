"""BRIG. Independent replication with and without a single canonical orientation."""

import json
import sys

import rtm_repair_memodaydory_carina as a
import rtm_repair_memodaydory_yawl as y
import torch
from rtm_repair_memodaydory_yawl import g, k, require


def predict(net, freq, trained):
    core, sign = y.canonical(freq)
    x, cal = k.features(core)
    mem = g.memory(net, x)
    out = {}
    for m in (*a.MODES, "linear", "literal"):
        out[m] = sign * y.estimate(
            net, core, mem, cal, trained.get(m, trained["matrix"]), m
        )
    return out


def audit(out, mirrored):
    for m, v in out.items():
        require(v.equal(-mirrored[m]), "Orientation")
    for m in ("exact", "literal"):
        require((out[m] - out["matrix"]).abs().max() < 1e-9, "Expansion")


def paired(group, cases, sigma, kind):
    ref = a.responses(group["matrix"], kind, cases, False)
    plain = a.responses(group["plain_matrix"], kind, cases, False)
    record = a.record(plain, ref)
    advantage = a.expect(group["matrix"], sigma, kind) - a.expect(
        group["plain_matrix"], sigma, kind
    )
    delta = advantage[:, 3]
    size = len(delta)
    return {
        "wins": int((delta > 1e-12).sum()),
        "losses": int((delta < -1e-12).sum()),
        "minExcludingOne": float((delta.sum() - delta.max()) / (size - 1)),
        "bySigma": [
            record[sigma[cases.index] == v].sum(0).tolist() for v in (-1, 0, 1)
        ],
    }


@torch.no_grad()
def measure(path, seed):
    with open(path) as file:
        raw = json.load(file)[str(seed)]
    theta = {
        r: {m: torch.tensor(x, dtype=g.DT) for m, x in methods.items()}
        for r, methods in raw.items()
    }
    net = g.network(seed)
    sigma, log = k.data(seed, False)
    freq = k.counts(log)
    est = predict(net, freq, theta["canonical"])
    audit(est, predict(net, y.mirror(freq), theta["canonical"]))
    x, cal = k.features(freq)
    mem = g.memory(net, x)
    for m, t in theta["plain"].items():
        est["plain_" + m] = y.estimate(net, freq, mem, cal, t, m)
    est["population"] = k.posterior(freq)
    est["zero"] = torch.zeros_like(sigma)
    literal = est.pop("literal")
    trees = {}
    for budget in (1, 2):
        trees[budget] = {}
        for kind in a.f.KINDS:
            group = {m: a.plan(t, kind, budget) for m, t in est.items()}
            for other in (group["exact"], a.plan(literal, kind, budget)):
                require(
                    all(i.equal(j) for i, j in zip(group["matrix"], other)),
                    "Trace mismatch",
                )
            trees[budget][kind] = group
    cases = a.targets(sigma, seed)
    results = {
        "mse": {m: float((t - sigma).square().mean()) for m, t in est.items()},
        "ties": int((y.canonical(freq)[1] == 0).sum()),
    }
    for budget, kinds in trees.items():
        results[str(budget)] = {
            "scores": {
                kind: a.grade(group, cases, sigma, kind)
                for kind, group in kinds.items()
            },
            "paired": {
                kind: paired(group, cases, sigma, kind) for kind, group in kinds.items()
            },
        }
    return results


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    reports = {seed: measure(sys.argv[1], seed) for seed in y.SEEDS}
    print(
        json.dumps(
            {
                "seeds": reports,
                "expectedFields": ["H", "J", "checks", "net"],
                "sampleFields": a.FIELDS,
                "comparison": "canonical matrix minus method",
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
