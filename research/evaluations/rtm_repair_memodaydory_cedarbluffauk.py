"""Replicate the independent-group policy with two additional live gate controls."""

import json

import numpy as np
import rtm_repair_memodaydory_aspenglenrail as h
from rtm_repair_memodaydory_aspenglenrail import a, b, c, d, m

SEEDS = range(267101001, 267101013)


def read(trace, rule, prior):
    states = b.run([(row, row[3].sum(1)) for row, _, _ in trace], prior, rule=rule)
    return [
        m.g.pick(row[3], b.mode(s), row[5])
        for (row, _, _), s in zip(trace, states, strict=True)
    ]


def trial(seed, k, params):
    counts, prior, weights = params
    rule = c.policy(weights[0])
    logs = [
        d.live(seed, k, counts, prior, rule, method, h.release) for method in d.METHODS
    ]
    for (row, ids, _), (other, ref, _) in zip(logs[0], logs[2], strict=True):
        assert row[2] == other[2] and np.array_equal(row[7], other[7])
        assert ids["memory"] == ref["separate"]
    for name, coef in (("constant", weights[1]), ("static", c.INIT)):
        cov = c.policy(coef)
        compare = d.live(seed, k, counts, prior, cov, "memory", h.release)
        assert read(compare, cov, prior) == [ids["memory"] for _, ids, _ in compare]
        for (_, ids, _), pred in zip(logs[0], read(logs[0], cov, prior), strict=True):
            ids[name] = pred
        logs.append(
            [(row, {"policy_" + name: ids["memory"]}, {}) for row, ids, _ in compare]
        )
    return m.score(seed, k, logs)


def batch(seed):
    params = h.fit(seed)
    return [trial(seed, k, params) for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
