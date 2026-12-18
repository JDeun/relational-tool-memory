"""R2433–2436. Separate the mean weight from its allocation across verifications."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_trust_isotonic_score as iso
import torch

transfer = iso.transfer
old = iso.old
model = iso.model
TRANSFER = "3d6967626c7f4b6759f84ee7b7a86698b86eaba392aab1c9e25bef98d63677e9"
CAL = "cfacc99d10f2b16dea2aa4be0ee5c543376318f6e4184157d413f109ca9cb8f7"


def moments(a, stop, error):
    assert a.shape == stop.shape == error.shape
    assert ((a >= 0) & (a <= 1)).all() and np.isin(error, [0, 1]).all()
    groups = (stop * 2 + error).astype(int)
    w = np.broadcast_to(old.W, a.shape)
    mu = np.empty_like(a, dtype=float)
    var = np.empty_like(mu)
    for k in np.unique(groups):
        mask = groups == k
        values = a[mask]
        weights = w[mask] / w[mask].sum()
        m = weights @ values
        v = weights @ ((values - m) ** 2)
        assert abs(v + m * m - weights @ values**2) < 1e-12
        mu[mask], var[mask] = m, v
    assert abs(old.mean(mu) - old.mean(a)) < 1e-12
    return mu, var


def losses(base, full, y, a, stop, error):
    m, v = moments(a, stop, error)
    d = full - base

    def loss(u):
        return (base + u[..., None] * d - y) ** 2

    actual = loss(a)
    avg = loss(m)
    cost = v[..., None] * d * d
    random = avg + cost
    np.testing.assert_allclose(
        random,
        (base - y) ** 2
        + 2 * m[..., None] * d * (base - y)
        + (m * m + v)[..., None] * d * d,
        atol=1e-13,
        rtol=0,
    )
    return actual, avg, random, cost


def load(ctx):
    def read(name, lock):
        path = iso.port.DATA.with_name("rtm-autoresearch-" + name + ".json")
        assert model.sha(path) == lock
        return json.loads(path.read_text())

    ref = read("2418-trust", transfer.REF)
    held = read("2425-transfer", TRANSFER)
    adjusted = read("2432-isotonic", CAL)
    j, wrong, a = iso.policies(ctx, adjusted["source"])
    policies = {
        "0.8B": (a["original"], ref, "internal"),
        "0.8B-fast": (a["linearized"], ref, "linearized"),
        "direct": (a["direct"], ref, "direct"),
    }
    for name in ("internal", "cal_linearized", "cal_direct"):
        policies["cal_internal" if name == "internal" else name] = (
            a[name],
            adjusted,
            name,
        )
    for key, doc in held["backbones"].items():
        new, _ = transfer.verify(key, doc["reader"]["source"], ctx[2])
        for k, suffix in (("internal", ""), ("linearized", "-fast")):
            policies[key + suffix] = (new[k], doc, k)
    return j, wrong, policies


def reduce(x):
    return np.einsum("hpt,p->ht", x, old.W).reshape(3, 128, 64)


def profile(replay, ctx, inputs, stop, schedule):
    base, q = replay[:2]
    j, wrong, policies = inputs
    idx = (*np.indices(stop.shape), stop)
    full, _ = old.prior.memory.apply(base, q, ctx[1], stop, j[idx])
    risks = old.trial.review.previous
    y = risks.score.prior.prev.source.direct.load()[3].reshape(384, 1, 64)
    half, masks = risks.risks((base + 0.5 * (full - base))[None])

    def compare(delta):
        return {
            phase: old.trial.compare(delta, masks[phase], ctx[-1])
            for phase in old.prior.dev.PHASES
        }

    rows = {}
    deltas = {}
    for key, (alpha, doc, k) in policies.items():
        actual, avg, random, cost = map(
            reduce, losses(base, full, y, alpha[idx], stop, wrong[idx])
        )
        assert abs(actual.mean() - doc["profiles"][schedule]["brier"][k]) < 1e-13
        level = half[0] - avg
        assignment = avg - actual
        shuffled = random - actual
        np.testing.assert_allclose(
            level + assignment, half[0] - actual, rtol=0, atol=1e-13
        )
        np.testing.assert_allclose(shuffled - cost, assignment, rtol=0, atol=1e-13)
        rows[key] = {
            "brier": float(actual.mean()),
            "meanBrier": float(avg.mean()),
            "level": compare(level),
            "assignment": compare(assignment),
            "overRandom": compare(shuffled),
            "cost": compare(cost),
        }
        deltas[key] = assignment
    pairs = {
        key: compare(deltas[key] - deltas[key + "-fast"])
        for key in ("0.8B", *iso.port.OUTPUTS)
    }
    pairs["cal_minus_direct"] = compare(deltas["cal_internal"] - deltas["cal_direct"])
    pairs["cal_minus_fast"] = compare(deltas["cal_internal"] - deltas["cal_linearized"])
    return {"policies": rows, "pairedAssignment": pairs}


def report(replay):
    ctx = old.score.test.prepare(replay)
    with redirect_stdout(sys.stderr):
        inputs = load(ctx)
    early = ctx[4]["internal"]
    profiles = {
        k: profile(replay, ctx, inputs, stop, k)
        for k, stop in (("alarm", early), ("fourth", np.full_like(early, 3)))
    }
    return {
        "run": 2436,
        "sources": [transfer.REF, TRANSFER, CAL],
        "draws": len(ctx[-1]),
        "profiles": profiles,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        out = report(old.trial.prior.replay())
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))
