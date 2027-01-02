"""Separate net preservation from no additional general mistakes."""

import json
from fractions import Fraction as F

import numpy as np
import rtm_repair_memodaydory_dawnvalleytern as paired
from rtm_repair_memodaydory_dawnvalleytern import a, d, e

SEEDS = range(170101001, 170101005)
RATES = (0.0, 0.6, 0.9, 0.98)


def proof():
    score = []
    for personal in (False, True):
        general = tool = F(0)
        for prob in (F(9, 10), F(3, 5)):
            for bit in (F(7, 10), F(13, 20)):
                u = prob if personal else F(3, 4)
                choose_negative = u * bit > F(1, 2)
                general += (1 - prob) * (not choose_negative) / 4
                tool += prob * (bit if choose_negative else 1 - bit) / 4
        score.append((general * 4, tool * 4 / 3))
    assert score == [(F(1, 2), F(21, 40)), (F(4, 5), F(107, 200))]
    return [[str(x) for x in pair] for pair in score]


class Prior(d.Joint):
    def __init__(self, seed, k, n):
        super().__init__(seed, 2 + k % 2, n)
        self.r = RATES[k // 2]
        rng = np.random.default_rng(seed + 12000)
        latent = rng.random(2 * n) < self.u
        self._rate = self.r * latent + (1 - self.r) * self.u
        code = rng.choice([-1.0, 1.0], (8, 2 * n))
        self.source = 1.0
        try:
            self.source = code
            response = (
                self.source
                * np.where(latent, 1.0, -1.0)
                * np.where(rng.random(code.shape) < 0.8, 1.0, -1.0)
            )
            self.past = code * response
        finally:
            self.source = 1.0

    def reveal(self):
        self.u = self._rate
        return super().reveal()


def infer(u, past, r):
    odds = u / (1 - u) * 4.0 ** past.sum(0)
    h = odds / (1 + odds)
    p = u * np.where(past > 0, 0.8, 0.2).prod(0)
    q = (1 - u) * np.where(past < 0, 0.8, 0.2).prod(0)
    err = float(abs(h - p / (p + q)).max())
    return r * h + (1 - r) * u, err


def choose(seed, n):
    return np.random.default_rng(seed + 6000).integers(3, size=n)


def run(seed, k, n, coef):
    job = Prior(seed, k, n)
    base = job.observe()
    u, err = infer(base.u, job.past, job.r)
    w = base._replace(u=u)
    assert np.all((u > 0) & (u < 1))
    act = choose(seed, 2 * n)
    y = job.ask(act)
    x = job.reveal()
    joint = d.channels(w, coef)
    ind = d.channels(w, coef, True)
    alt = e.expanded(w, coef)
    err = max(err, *[float(abs(i - j).max()) for i, j in zip(joint, alt)])

    def vote(t, s):
        return d.predict(t, s, act, y, x)

    pred = {
        "memory": vote(w, joint),
        "direct": vote(w, alt),
        "independent": vote(w, ind),
        "pooled": vote(base, joint),
        "neither": vote(base, ind),
        "reverse": vote(w, d.channels(w, coef * np.array([[1], [-1]]))),
        "recent": vote(w, paired.recent(w, coef)),
        "none": a.decide(w, x, a.e.stats(w.z)[0]),
    }
    pred["guard"] = np.maximum(pred["memory"], pred["independent"])
    return job, w, act, x, y, pred, err


def trial(seed, k, coef, n=2048):
    job, w, act, _x, _y, pred, err = run(seed, k, n, coef)
    src = pred["independent"]
    dst = pred["memory"]
    assert np.all(pred["guard"] >= src)
    return job.score(
        pred,
        err,
        {
            "route": a.counts(act),
            "swap": [
                int((src > dst).sum()),
                int((src < dst).sum()),
                int((w.u <= 0.5).sum()),
            ],
        },
    )


def batch(seed):
    coef = e.train(seed)[0]
    return [proof(), [trial(seed + 100 * k, k, coef) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
