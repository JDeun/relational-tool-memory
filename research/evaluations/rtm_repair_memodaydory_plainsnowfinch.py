"""Identical observational channels with different causal behavior after an edit."""

import json
from fractions import Fraction as F
from typing import NamedTuple

import numpy as np
import rtm_repair_memodaydory_pinecrownchat as q

SEEDS = range(160101001, 160101005)
CASES = range(8)
RATE = np.array([0.26, 0.74])


def proof():
    p, e, c = F(1, 5), F(1, 10), F(12, 25)
    same = (1 - p) * (1 - e) + p * e
    assert same == c + (1 - c) / 2 == F(37, 50)
    iw = (1 - p) * e / (1 - same)
    cw = 1 - p
    flip = (cw - F(1, 2)) / (cw - iw)
    assert flip == F(39, 64)
    return list(map(str, [same, (1 - p) * (1 - e) / same, iw, cw, flip]))


class Log(NamedTuple):
    original: np.ndarray
    request: np.ndarray
    response: np.ndarray


def edit(log):
    v = log.response.copy()
    v[0] ^= 1
    return log._replace(response=v)


def evidence(log):
    return np.where(
        log.original == log.request, 0, np.where(log.request == log.response, 1, -1)
    )


def posterior(delta):
    return 1 / (1 + np.exp(-delta * np.log(37 / 13)))


def match_prob(flag, ans, p_copy):
    return (1 - p_copy) * np.where(flag == ans, 36 / 37, 4 / 13) + p_copy * 0.8


def tool_prob(flag, ans, p_copy):
    v = match_prob(flag, ans, p_copy)
    return np.where(flag == 1, v, 1 - v)


class Past:
    def __init__(self, rng, copy, k, err=0.2):
        t = rng.integers(2, size=(k, len(copy)))
        self.flag = t ^ (rng.random(t.shape) < err)
        self._fixed = np.where(
            copy, rng.integers(2, size=t.shape), t ^ (rng.random(t.shape) < 0.1)
        )
        self._copy = copy & (rng.random(t.shape) < 0.48)
        self.coin = rng.integers(2, size=t.shape)
        self.calls = 0

    def confirm(self, idx):
        self.calls += self.flag[idx].size
        return np.where(self._copy[idx], self.flag[idx], self._fixed[idx])

    def run(self, action):
        initial = self.flag.copy()
        ask = {"flip": 1 - initial, "stay": initial, "random": self.coin}[action]
        try:
            self.flag[:] = ask
            answer = self.confirm(slice(None))
        finally:
            self.flag[:] = initial
        assert np.array_equal(initial, self.flag)
        return Log(initial, ask.copy(), answer)


def natural(rng, copy, err=0.2):
    t = rng.integers(2, size=copy.shape)
    f = t ^ (rng.random(t.shape) < err)
    a = np.where(
        copy, f ^ (rng.random(t.shape) < 0.26), t ^ (rng.random(t.shape) < 0.1)
    )
    return t, f, a


def report(target, groups, pred, **kw):
    base = pred["memory"]
    scores = {k: q.score(target, base, v) for k, v in pred.items()}
    good = base == target

    def by_type(a):
        ok = a == target
        return [
            [
                int(z.sum())
                for z in (mask, mask & ok, mask & good & ~ok, mask & ~good & ok)
            ]
            for mask in (groups == 0, groups == 1)
        ]

    return dict(scores=scores, groups={k: by_type(v) for k, v in pred.items()}, **kw)


def trial(seed, k, n=2048):
    rng = np.random.default_rng(seed)
    copy = rng.integers(2, size=2 * n) if k not in (4, 5) else np.full(2 * n, k - 4)
    err = 0.35 if k == 6 else 0.2
    count = 2 ** min(k, 3)
    past = Past(rng, copy, count, err)
    log = past.run("flip")
    t, f, a = natural(rng, copy ^ (k == 7), err)

    def vote(p):
        return (tool_prob(f, a, p) > 0.5).astype(int)

    orig = evidence(log).sum(0)
    prob = posterior(orig)
    pred = {
        "memory": vote(prob),
        "stay": vote(posterior(evidence(past.run("stay")).sum(0))),
        "random": vote(posterior(evidence(past.run("random")).sum(0))),
        "remove": vote(0.5),
        "invert": vote(1 - prob),
        "copy": vote(1.0),
        "independent": vote(0.0),
    }
    assert past.calls == 6 * n * count and np.array_equal(pred["remove"], pred["stay"])
    delta = orig.copy()
    states = []
    error = 0.0
    for _ in range(4):
        sign = evidence(log)
        raw = np.where(
            sign[:, :, None] == 0, 0.74, np.where(sign[:, :, None] == 1, RATE, 1 - RATE)
        ).prod(0)
        p = posterior(delta)
        error = max(error, float(abs(p - raw[:, 1] / raw.sum(1)).max()))
        states.append((*log, p, vote(p)))
        log = edit(log)
        delta += evidence(log)[0] - sign[0]
    for z, y in zip(states[:2], states[2:]):
        for v, u in zip(z, y):
            assert np.array_equal(v, u)
    assert error < 2.0e-12
    return report(
        t,
        t,
        pred,
        error=error,
        conflict=int((f != a).sum()),
        tied=int((orig == 0).sum()),
        changed=int((states[0][-1] != states[1][-1]).sum()),
    )


def batch(seed):
    return [proof(), [trial(seed + k * 100, k) for k in CASES]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
