"""R1746. Independent prefix recursion and a pathwise dual certificate."""

import json
from itertools import product

import numpy as np
import rtm_trust_cause_stop_trial as trial
import torch

seal = trial.seal
REF = "95b84516449594f1d8cd4510f8dd6bbd3814d66bc6b6c545d0a635418f0feb89"
SOFT = "883db996a94bb7e84dbaf9584f4ab0115d47b4d4489563585dfcce2d8b51b9a2"


def distribution():
    bits = np.array(list(product((0, 1), repeat=8)))
    mass = np.zeros(256)
    for boundary in range(1, 9):
        for a, b in ((0.01, 0.25), (0.25, 0.01)):
            rates = np.array([a] * boundary + [b] * (8 - boundary))
            mass += np.where(bits, rates, 1 - rates).prod(1) * (
                0.25 if boundary == 8 else 1 / 28
            )
    assert abs(mass.sum() - 1) < 1e-13
    return [mass.reshape(2**i, -1).sum(1) for i in range(9)]


def rewards(data, y, prob):
    _, index, q, p, _ = data
    # Compute each prefix once. Later transmission errors are never used.
    gains = []
    for t in range(8):
        i, j = np.nonzero(index == t)
        start = np.flatnonzero(np.r_[True, i[1:] != i[:-1]])
        assert len(start) == len(y)
        rows = []
        for prefix, weight in enumerate(prob[t + 1]):
            bit = prefix % 2
            branches = prob[t + 1][2 * (prefix // 2) : 2 * (prefix // 2) + 2]
            a = branches[0] * q[bit, i, j]
            b = branches[1] * q[1 - bit, i, j]
            pred = (a * p[bit, i, j] + b * p[1 - bit, i, j]) / (a + b)
            save = (pred - y[i, j]) ** 2 - (p[0, i, j] - y[i, j]) ** 2
            rows.append(weight * np.add.reduceat(save, start))
        gains.append(np.stack(rows, 1))
    original = ((p[0] - y) ** 2).sum(1)
    base = original + sum(g.sum(1) for g in gains)
    return gains, base


def merge(children):
    return children[:, ::2] + children[:, 1::2]


def certificate(gains, prob):
    # Values are already multiplied by the probability of their prefix.
    v = [gains[-1]]
    for g in reversed(gains[:-1]):
        v.append(np.maximum(g, merge(v[-1])))
    v.reverse()
    root = v[0].sum(1)
    future = np.zeros((len(root), len(prob[-1])))
    bound = np.full_like(future, -np.inf)
    error = 0.0
    for i, (g, value) in enumerate(zip(gains, v, strict=True)):
        parent = merge(value) / prob[i]
        surprise = value / prob[i + 1] - np.repeat(parent, 2, axis=1)
        err = np.max(abs(merge(surprise * prob[i + 1]) / prob[i]))
        error = max(error, float(err))
        repeat = len(prob[-1]) // len(prob[i + 1])
        future += np.repeat(surprise, repeat, axis=1)
        bound = np.maximum(bound, np.repeat(g / prob[i + 1], repeat, axis=1) - future)
    equality = float(np.max(abs(bound - root[:, None])))
    assert max(equality, error) < 1e-11
    return root, {"maxCenteredIncrement": error, "maxDualGap": equality}


def held():
    path = trial.panel.root / "rtm-autoresearch-1744-trial.json"
    assert seal.sha(path) == REF
    doc = json.loads(path.read_bytes())
    source, data = seal.reader.inputs()
    assert seal.panel.digest(json.loads(seal.SEAL.read_bytes())) == doc["seal"]
    assert (
        seal.sha(trial.panel.PATH)
        == json.loads(seal.SEAL.read_bytes())["files"][trial.panel.PATH.name]
    )
    y = []
    for it in source["entries"]:
        v = it["version"]
        raw = seal.target(v)
        assert seal.sha(raw) == doc["source"][str(v)]["sha256"]
        y.append(trial.decode(it, trial.panel.b.fresh.read(raw), doc["seal"])[0])
    valid = np.array([e["matched"] for e in source["entries"]], bool).ravel()
    prob = distribution()
    gains, base = rewards(data, np.stack(y).reshape(256, 64), prob)
    return doc, valid, gains, base, prob


def report():
    doc, valid, gains, base, prob = held()
    optimum, checks = certificate(gains, prob)
    path = trial.panel.root / "rtm-autoresearch-1745-soft.json"
    assert seal.sha(path) == SOFT
    old = json.loads(path.read_bytes())["results"]["fresh"]
    out = {}
    for name, start in (("usual", 0), ("shifted", 128)):
        ids = np.flatnonzero(valid[start : start + 128]) + start
        ref = doc["panels"][name]["brier"]
        best = min(
            (v, k)
            for k, v in ref.items()
            if k.startswith("at")
            or k in ("value", "variance", "gap", "error", "uniform")
        )
        assert abs(base[ids].mean() / 64 - ref["delayed"]) < 1e-12
        for i, g in enumerate(gains):
            assert abs((base - g.sum(1))[ids].mean() / 64 - ref[f"at{i + 1}"]) < 1e-12
        floor = float((base - optimum)[ids].mean() / 64)
        upper = best[0] - floor
        assert abs(upper - old[name]["maxAboveDirectTiming"]) < 1e-12
        out[name] = {
            "best": best[1],
            "control": best[0],
            "lowerBrier": floor,
            "maxGain": upper,
            "shortfall": 0.0005 - upper,
        }
    return {
        "run": 1746,
        "source": REF,
        "checks": checks,
        "panels": out,
        "infeasible": any(v["maxGain"] < 0.0005 for v in out.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
