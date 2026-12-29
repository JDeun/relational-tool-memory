"""Conditional value of role information under the correct generative law."""

import json

import numpy as np
import rtm_repair_memodaydory_dewcrestdove as d
import rtm_repair_memodaydory_pewterbrambling as judge
from rtm_repair_memodaydory_rosemeadowfinch import b, c, m, tables, z

SEEDS = range(156801001, 156801005)
POLICIES = {
    "memory": (0, 0),
    "current": (1, 1),
    "fresh": (2, 2),
    "read": (1, 0),
    "request": (0, 1),
}


def evidence(v, prior):
    w = prior.reshape(-1, 3, 3) / np.outer(b.ALPHA, b.ALPHA)
    return np.einsum("ni,nij,nj->n", v[:, 0, :3], w, v[:, 1, :3])


def compare(end, obs, coin, priors):
    picks = [z.joint.select(end, p, obs, coin)[0] for p in priors]
    full = priors[0]
    mass = evidence(end[0], full)
    prior_score = judge.expectation(
        m.normalize(end[0], full), m.normalize(end[0], full)
    )[:, 2]
    gain = z.joint.gains(end, full, obs)
    n = len(coin)
    scores = np.zeros((n, 2, 3, 3))
    err = 0.0
    for axis in range(2):
        total = np.zeros(n)
        for row in end[1:]:
            part = end[0].copy()
            part[:, axis] = row[:, axis]
            w = evidence(part, full) / mass
            total += w
            actual = m.normalize(part, full)
            raw = judge.enumerate_scores(actual, actual, "joint")
            for j, p in enumerate(priors):
                expected = judge.expectation(m.normalize(part, p), actual)
                if j == 0:
                    err = max(err, float(abs(expected[:, 2] - raw[:, 2]).max()))
                scores[:, axis, j] += expected * w[:, None]
        err = max(
            err,
            float(abs(total - 1).max()),
            float(abs(scores[:, axis, 0, 2] - gain[:, axis] - prior_score).max()),
        )
    result = {}
    for k, (query, answer) in POLICIES.items():
        value = scores[np.arange(n), picks[query], answer]
        if k == "memory":
            best = value
        diff = best[:, 2] - value[:, 2]
        assert diff.min() >= -2e-12
        result[k] = [
            value.sum(0).tolist(),
            float(diff.sum()),
            float(diff @ diff),
            int((picks[query] != picks[0]).sum()),
        ]
    assert err < 2e-12
    return result, err


def trial(seed, k, plan, table, n=4096):
    special = k > 1
    new = k % 2 == 1
    generate = d.scenarios if special else z.scenarios
    (tags, stream), _, _ = generate(seed, n, 9 if new else 7)
    _, idx = z.history(stream, plan, n)
    r = np.array([0.25, 0, 0.125, 0, 0.25, 0, 0.125, 0, 0.25])
    if special:
        r = r * 0.2 + 0.8 * np.array([0, 0, 0.5, 0, 0, 0, 0.5, 0, 0])
    past, rows, _ = z.records(z.evidence(table, idx), tags, r, 0.05 if special else 0.1)
    weight = np.broadcast_to(z.WEIGHTS, (n, 4))
    post = weight if new else z.normalize(weight * past.prod(0))
    priors = [z.prior(post, rows), z.prior(weight, rows), rows[:, 3]]
    t = next(stream)
    _, addr = b.prefix(t, plan)
    obs = c.symbol(*t.read(5))
    end = b.ending(plan, addr, obs, b.Params())
    result, err = compare(end, obs, t.coins[5][:, 0], priors)
    assert t.calls == 5 * n
    if new:
        for key in ("current", "read", "request"):
            assert result[key] == result["memory"]
    return result, err


def study(seeds):
    plan, table = tables()
    return [[trial(seed + j * 100, j, plan, table) for j in range(4)] for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
