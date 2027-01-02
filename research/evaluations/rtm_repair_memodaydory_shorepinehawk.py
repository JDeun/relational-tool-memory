"""Learn the two conditional response moments from randomized calibration calls."""

import json

import numpy as np
import rtm_repair_memodaydory_duskliftdove as d
from rtm_repair_memodaydory_duskliftdove import a

SEEDS = range(168901001, 168901005)


class Calibration:
    def __init__(self, rng, n, h, coef):
        self.rng = rng
        self.source = 1.0
        self.log, state = a.c.t.history(rng, n // 2, h, a.c.v.MODELS)
        self._cause = state.astype(float) * 2 - 1
        self._coef = coef
        self.h = h

    def probe(self, act):
        p = a.c.m.filter_state(a.c.m.odds(self.log.ask(True), g=0.45), self.h)
        try:
            code = self.rng.choice([-1.0, 1.0], len(act))
            self.source = code
            alpha, delta = self._coef[:, act]
            corr = alpha + delta * self._cause
            reply = self.source * np.where(
                self.rng.random(len(act)) < (1 + corr) / 2, 1.0, -1.0
            )
            return p * 2 - 1, reply * code
        finally:
            self.source = 1.0


def estimate(act, history, reply):
    coef = np.empty((2, 3))
    simple = np.zeros_like(coef)
    for j in range(3):
        ix = act == j
        x = history[ix]
        y = reply[ix]
        slope = ((x - x.mean()) @ y) / ((x - x.mean()) @ (x - x.mean()))
        intercept = y.mean() - slope * x.mean()
        left, right = np.clip([intercept - slope, intercept + slope], -1, 1)
        coef[:, j] = [(left + right) / 2, (right - left) / 2]
        simple[0, j] = y.mean()
    return coef, simple


def train(seed, n=32768):
    rng = np.random.default_rng(seed + 10000)
    act = rng.integers(3, size=n)
    job = Calibration(rng, n, 0.06, d.COEF)
    h, y = job.probe(act)
    assert job.source == 1.0
    coef, simple = estimate(act, h, y)
    pred = coef[0, act] + coef[1, act] * h
    stat = [
        float(np.mean(y**2)),
        float(np.mean((pred - y) ** 2)),
        float(np.max(abs(coef - d.COEF))),
    ]
    return coef, simple, stat


def expanded(w, coef):
    m, z, cc = a.e.stats(w.z)
    alpha, delta = coef[:, :, None] if coef.ndim == 2 else coef
    plus = (alpha + delta) * (1 + w.d) * 0.5
    minus = (alpha - delta) * (1 - w.d) * 0.5
    return m * w.d, (plus + minus) * z, (plus - minus) * cc


def selection(w, coef, fn=d.channels, guard=False):
    ix = np.flatnonzero(w.u > 0.5)
    active = a.view_at(w, ix)
    sub = coef if coef.ndim == 2 else coef[:, :, ix]
    rows = fn(active, sub)
    gain = d.gains(active, rows, guard)
    act = np.full(len(w.u), 3)
    act[ix] = a.choice(gain)
    return act, ix, rows, gain


def active_answer(w, x, act, y, ix, rows):
    out = np.ones(len(w.u), int)
    out[ix] = d.predict(a.view_at(w, ix), rows, act[ix], y[ix], x[ix])
    return out


def trial(seed, k, coef, simple, n=2048):
    job = d.Joint(seed, k, n)
    w = job.observe()
    act, ix, rows, val = selection(w, coef)
    ref, _, wide, v = selection(w, coef, expanded)
    assert np.array_equal(act, ref)
    err = max(
        float(abs(i - j).max(initial=0.0)) for i, j in zip((*rows, val), (*wide, v))
    )
    configs = d.controls(w, coef)
    for key, view, par in [
        ("known", w, d.COEF),
        ("constant", w, simple),
        ("reverse", w, coef * np.array([[1], [-1]])),
        ("reset", w._replace(d=np.zeros_like(w.d)), coef),
        ("erase", w._replace(z=a.c.r.erase(w.z)), coef),
    ]:
        u = d.channels(view, par)
        configs[key] = (u, a.choice(d.gains(view, u)))
    replies = {key: job.ask(i) for key, (_, i) in configs.items()}
    y = job.ask(act)
    x = job.reveal()
    pred = {
        key: d.predict(w, row, i, replies[key], x) for key, (row, i) in configs.items()
    }
    pred["memory"] = active_answer(w, x, act, y, ix, rows)
    pred["direct"] = active_answer(w, x, ref, y, ix, wide)
    return job.score(
        pred,
        err,
        {
            "route": a.counts(act),
            "comparison": [
                int((act != configs["known"][1]).sum()),
                int((act != configs["independent"][1]).sum()),
                len(ix),
            ],
        },
    )


def batch(seed):
    coef, simple, stat = train(seed)
    return [
        [stat, coef.tolist()],
        [trial(seed + 100 * k, k, coef, simple) for k in range(8)],
    ]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
