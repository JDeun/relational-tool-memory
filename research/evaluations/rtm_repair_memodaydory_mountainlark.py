"""Separate next-risk prediction from evidence for opening a change investigation."""

import json
from itertools import product

import numpy as np
import rtm_repair_memodaydory_brightcrane as b

SEEDS = range(55401001, 55401033)
CHOICES = list(product((1 / 96, 1 / 24, 1 / 12), (0.0, 1 / 8, 1 / 4, 1 / 2)))
START, END = np.asarray(CHOICES).T
FIX = CHOICES.index((1 / 24, 1 / 4))


def forecast(live):
    n, steps = live.shape
    risk = np.zeros((n, len(CHOICES)))
    w = np.ones_like(risk) / len(CHOICES)
    before = []
    for t in range(steps):
        prior = risk * (1 - END) + (1 - risk) * START
        before.append(np.stack([prior[:, FIX], (w * prior).sum(1)]))
        yes = np.where(live[:, t, None], b.ALT, 1 - b.ALT)
        no = np.where(live[:, t, None], b.P, 1 - b.P)
        likelihood = prior * yes + (1 - prior) * no
        risk = prior * yes / likelihood
        w *= likelihood
        w /= w.sum(1, keepdims=True)
    return np.stack(before, axis=-1)


def run(rng, span, n=256):
    day = np.arange(1, 65)
    first, end = span
    prob = np.where((day >= first) & (day <= end), b.ALT, b.P)
    live = rng.random((n, 64)) < prob
    ref = rng.random((n, 64)) < b.P
    old, pred = b.trace(live, ref)
    prior = forecast(live)
    loss = (np.concatenate([pred, b.P + (b.ALT - b.P) * prior]) - live) ** 2
    value = np.cumprod(1 + 0.8 * prior * (live.astype(int) - ref.astype(int)), axis=-1)
    times = np.where(np.concatenate([old[:2], value]) >= 20, day, 65).min(-1)
    counts = []
    for t in times:
        ok = t >= first
        counts.append(
            [
                int((t < first).sum()),
                int(((t >= first) & (t <= end)).sum()),
                int(((t > end) & (t < 65)).sum()),
                int((t == 65).sum()),
                int((np.minimum(t[ok], end + 1) - first + 1).sum()),
            ]
        )
    return {
        "scores": loss.mean((1, 2)).round(10).tolist(),
        "restore": loss[:, :, 16:24].mean((1, 2)).round(10).tolist(),
        "alarm": counts,
    }


def study(seeds=SEEDS):
    def trial(seed):
        rng = np.random.default_rng(seed)
        return [run(rng, s) for s in b.SPANS]

    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
