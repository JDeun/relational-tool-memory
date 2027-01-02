"""Paired alarms and prequential prediction. Unit is the full 64-step history."""

import json

import numpy as np

P = 0.05
ALT = 0.75
SPANS = ((65, 64), (13, 64), (37, 64), (13, 16))


def trace(a, b):
    n, steps = a.shape
    state = np.ones((3, n))
    bayes = np.zeros(n)
    root = []
    pred = []
    for j in range(steps):
        k = j + 1
        # Hazard 1/(k+1) corresponds to survival 1/k just before step k.
        prior = bayes + (1 - bayes) / (k + 1)
        hard = (state[0] >= 20).astype(float)
        soft = np.where(hard, 1.0, 0.5 * (state[0] >= 4))
        pred.append(P + (ALT - P) * np.stack([np.zeros(n), hard, soft, prior]))
        v = 1 + 0.8 * (a[:, j].astype(int) - b[:, j].astype(int))
        state[0] = (state[0] - 1 / (k + 1)) * v + 1 / (k + 1)
        state[1] *= v
        state[2] = np.maximum(state[2], 1) * v
        root.append(state.copy())
        lr = np.where(a[:, j], ALT / P, (1 - ALT) / (1 - P))
        bayes = prior * lr / (1 - prior + prior * lr)
    return np.stack(root, axis=-1), np.stack(pred, axis=-1)


def run(rng, span, n):
    start, end = span
    day = np.arange(1, 65)
    p = np.where((day >= start) & (day <= end), ALT, P)
    live = rng.random((n, 64)) < p
    ref = rng.random((n, 64)) < P
    factors, pred = trace(live, ref)
    first = np.where(factors >= 20, day, 65).min(axis=2)
    result = []
    for t in first:
        ok = t >= start
        delay = np.minimum(t[ok], end + 1) - start + 1
        result.append(
            [
                int((t < start).sum()),
                int(((start <= t) & (t <= end)).sum()),
                int(((end < t) & (t <= 64)).sum()),
                int((t == 65).sum()),
                int(delay.sum()),
            ]
        )
    return {
        "alarm": result,
        "brier": ((pred - live) ** 2).mean((1, 2)).round(10).tolist(),
    }


def study(start, count=32, n=256):
    def trial(seed):
        rng = np.random.default_rng(seed)
        return [run(rng, span, n) for span in SPANS]

    return [trial(s) for s in range(start, start + count)]


if __name__ == "__main__":
    print(
        json.dumps(
            [study(s) for s in (55201001, 55301001)], sort_keys=True, allow_nan=False
        )
    )
