"""Learn conditional rank changes from a fallible public device signal."""

import json

import numpy as np
import rtm_repair_memodaydory_pineduskfinch as m
from rtm_repair_memodaydory_pineduskfinch import a, d

SEEDS = range(194101001, 194101005)


def device(seed, k, history=False, flip=0.0):
    # The simulator returns frequencies and a public instrument reading.
    R, law = m.observed(seed + (6000 if history else 12000), k)
    rng = np.random.default_rng(seed + (10000 if history else 19000))
    indicator = rng.choice([False, True], size=R.shape[:2])
    switch = indicator ^ (rng.random(indicator.shape) < flip)
    ix = (-law).argsort(axis=2)[:, :, :2]
    swapped = law.copy()
    np.put_along_axis(
        swapped, ix, np.take_along_axis(law, ix[:, :, ::-1], axis=2), axis=2
    )
    now = np.where(switch[:, :, None], swapped, law)
    if not history:
        return R, indicator, now
    draw = np.random.default_rng(seed + 24000)
    freq = (
        np.stack(
            [draw.multinomial(256, p) for p in now.reshape(-1, R.shape[-1])]
        ).reshape(R.shape)
        / 256.0
    )
    return R, indicator, freq


def fit(seed, k):
    R, indicator, Y = device(seed, k, True, 0.10)
    x = m.features(R)

    def solve(mask):
        z = x[mask].reshape(-1, 4)
        return np.linalg.solve(z.T @ z + np.eye(4), z.T @ (Y - R)[mask].ravel())

    return solve(~indicator), solve(indicator), solve(np.ones_like(indicator))


def predict(R, flag, params):
    left, right, _pooled = params
    return np.where(flag[:, :, None], m.layer(R, right), m.layer(R, left))


def build(seed, k, flip=0.1):
    params = fit(seed, k)
    R, flag, law = device(seed, k, False, flip)
    return (
        predict(R, flag, params),
        law,
        {
            "plain": R,
            "pooled": m.layer(R, params[2]),
            "swapped": predict(R, ~flag, params),
        },
    )


def inspect(seed, k, *args):
    return {"weight": np.asarray(fit(seed, k)).ravel().tolist()}


def trial(seed, k, trained, n=256):
    return m.trial(seed, k, trained, n, diagnostic=inspect, builder=build)


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
