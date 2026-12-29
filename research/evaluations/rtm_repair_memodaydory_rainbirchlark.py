"""Replicate the two operating regimes with disjoint response streams."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_brightfirwren as shift
import rtm_repair_memodaydory_copperbrooktern as signed
import rtm_repair_memodaydory_raincedargull as calibration
from rtm_repair_memodaydory_pineduskfinch import a, d, initial_policy, observed

SEEDS = range(195901001, 195901005)
original = shift.device


def device(seed, k, history=False, flip=0.0):
    if not history:
        return original(seed, k, False, flip)
    R, law = observed(seed + 6000, k)
    rng = np.random.default_rng(seed + 10000)
    flag = rng.choice([False, True], size=R.shape[:2])
    switch = flag ^ (rng.random(flag.shape) < flip)
    ix = (-law).argsort(axis=2)[:, :, :2]
    swapped = law.copy()
    np.put_along_axis(
        swapped, ix, np.take_along_axis(law, ix[:, :, ::-1], axis=2), axis=2
    )
    now = np.where(switch[:, :, None], swapped, law)
    train = np.random.default_rng(np.random.SeedSequence(seed + 31000).spawn(1)[0])
    freq = (
        np.stack(
            [train.multinomial(256, p) for p in now.reshape(-1, R.shape[-1])]
        ).reshape(R.shape)
        / 256.0
    )
    return R, flag, freq


def first(seed, k):
    return d.graph(seed + 13000, k, (0.4, 0.72, 0.89, 0.98)[k // 2])


def trial(seed, k, trained, n=256):
    with (
        patch.object(shift, "device", device),
        patch.object(initial_policy.base, "table", first),
    ):
        row = signed.trial(seed, k, trained, n)
        row["calibration"] = calibration.trial(seed, k, trained, n)
    return row


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
