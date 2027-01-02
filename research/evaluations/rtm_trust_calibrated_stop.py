"""R1450. Calibrate the reliability of signs and strength without R1412 targets."""

import json
from functools import lru_cache

import numpy as np
import rtm_trust_shift_prefix as prior

trial, math, b, digest = prior.trial, prior.math, prior.b, prior.digest
PATH = trial.root / "rtm-autoresearch-1450-calibrated.json.gz"
COST = float(prior.COST)
GRID = math.GRID
ORDER = prior.ORDER
H = 8


def training():
    source = prior.model.fit.data
    doc = b.fresh.read(source.PATH)
    assert digest(doc) == prior.model.fit.LOCK
    s = np.asarray(doc["held"]["odds"]).reshape(8, 32, 64)[:, :, -1]
    t = source.trial
    assert digest(json.loads(t.SEAL.read_text())) == source.archive.BASE
    z = b.fresh.read(t.plan.OBS)
    assert digest(z) == json.loads(t.SEAL.read_text())["observations"]
    links = []
    for i, item in enumerate(z["entries"]):
        assert item["version"] == 1347 + i
        with t.fresh.active(1347 + i):
            links.append(t.plan.panel.source.plan.paths.audit.assignment(i, item)[2])
    flags = np.asarray(links, bool)
    assert flags.shape == s.shape and flags.sum() == 128
    return s.ravel(), flags.ravel()


def edges(n):
    assert n in (2, 4)
    return [0.0] if n == 2 else [-np.log(3), 0.0, np.log(3)]


def levels(s, n):
    return np.searchsorted(edges(n), s, side="right")


def estimate(s, flags, n):
    idx = levels(s, n)
    hist = np.stack([np.bincount(idx[flags == i], minlength=n) for i in (0, 1)])
    return hist, (hist + 1) / (hist.sum(1, keepdims=True) + n)


def probabilities(freq):
    assert freq.shape[0] == 2 and freq.min() > 0
    np.testing.assert_allclose(freq.sum(1), 1, rtol=0, atol=1e-12)
    return (1 - GRID[:, None]) * freq[0] + GRID[:, None] * freq[1]


def posterior(p, likelihood, state):
    weights = p * np.prod(likelihood ** np.asarray(state), axis=1)
    return weights / weights.sum()


def starting(likelihood, logs):
    if logs is None:
        return np.full(4, 0.25)
    n = likelihood.shape[1]
    states = np.bincount(levels(logs, n), minlength=n)
    w = posterior(np.full(4, 0.25), likelihood, states)
    return 0.5 * (w + w[::-1])


def tree(start, likelihood):
    n = likelihood.shape[1]
    policy = {}

    @lru_cache
    def solve(state):
        p = posterior(start, likelihood, state)
        rate = float(p @ GRID)
        risk = rate * (1 - rate)
        check = None
        if sum(state) < H:
            cost = 0.0
            for i, m in enumerate(p @ likelihood):
                child = list(state)
                child[i] += 1
                cost += m * solve(tuple(child))
            check = COST + cost
        stop = check is None or risk <= check
        policy[state] = (stop, rate)
        return risk if stop else check

    value = float(solve((0,) * n))
    return policy, value


def walk(policy, n, recent, limit=None):
    state = [0] * n
    for k in range(H + 1):
        stop, rate = policy[tuple(state)]
        if (limit is None and stop) or k == limit:
            return k, rate
        state[levels(recent[ORDER[k]], n)] += 1
    raise AssertionError


def decide(freq, h, recent, kind):
    likelihood = probabilities(freq)
    p = starting(likelihood, h)
    policy, value = tree(p, likelihood)
    n = freq.shape[1]
    sizes = {}
    rates = {}
    sizes[kind], rates[kind] = walk(policy, n, recent)
    if kind == "calibrated":
        for k in range(9):
            name = f"fixed{k}"
            sizes[name], rates[name] = walk(policy, n, recent, k)
        used = sizes[kind]
        selected = [recent[i] for i in ORDER[:used]]
        sizes["raw"] = used
        rates["raw"] = math.priors(h, selected + [0.0] * (8 - used))[0]["joint"]
    return sizes, rates, value


def forecast(doc, s, flags):
    info = {}
    frequencies = {}
    for n in (2, 4):
        hist, freq = estimate(s, flags, n)
        frequencies[n] = freq
        info[str(n)] = {"counts": hist.tolist(), "conditional": freq.tolist()}
    rows = []
    for prev, item in zip(doc["history"], doc["entries"], strict=True):
        recent = item["calibration"]["logs"]
        h = prev["logs"]
        sizes, rates, expectation = {}, {}, {}
        for key, n, past in (
            ("calibrated", 4, h),
            ("no_past", 4, None),
            ("sign", 2, h),
        ):
            nn, rr, expectation[key] = decide(frequencies[n], past, recent, key)
            sizes.update(nn)
            rates.update(rr)
        t = item["target"]
        tool = {
            k: math.mix(t["odds"], t["force"], t["ignore"], r)[0].tolist()
            for k, r in rates.items()
        }
        rows.append(
            {"sizes": sizes, "rates": rates, "expected": expectation, "tool": tool}
        )
    out = {
        field: {k: [r[field][k] for r in rows] for k in rows[0][field]}
        for field in rows[0]
    }
    return {
        "run": 1450,
        "training": prior.model.fit.LOCK,
        "inputs": digest(doc),
        "info": info,
        **out,
    }


if __name__ == "__main__":
    assert not PATH.exists()
    doc = b.fresh.read(prior.panel.INPUT)
    assert digest(doc) == json.loads(trial.SEAL.read_text())["inputs"]
    result = forecast(doc, *training())
    b.fresh.write(PATH, result)
    assert b.fresh.read(PATH) == result
    print(digest(result), result["info"], result["sizes"]["calibrated"])
