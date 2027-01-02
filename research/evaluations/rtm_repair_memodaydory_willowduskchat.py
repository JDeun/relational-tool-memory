"""Estimate and invert a public link when delayed observations are corrupted."""

import json

import numpy as np
import rtm_repair_memodaydory_redhillmagpie as k
from rtm_repair_memodaydory_redhillmagpie import a, d

SEEDS = range(186301001, 186301005)


def transmit(mask, response, seed):
    rng = np.random.default_rng(seed + 11000)
    reference = rng.choice([-1, 1], (4, 1024))
    rho = np.array([0.90, 0.45, 0.0, -0.80])
    truth = (rho + 1) / 2
    output = reference * np.where(rng.random(reference.shape) < truth[:, None], 1, -1)
    labels = np.random.default_rng(seed + 13000).integers(4, size=len(mask))
    z = np.zeros_like(response)
    z[mask] = response[mask] * np.where(
        np.random.default_rng(seed + 22000).random(mask.sum()) < truth[labels[mask]],
        1,
        -1,
    )
    return labels, reference, output, z


def decode(labels, reference, output, z):
    estimates = (reference * output).mean(1)
    filtered = np.where(abs(estimates) < 0.08, 0.0, estimates)
    gain = filtered[labels]
    exact = sum(sign * (1 + sign * z * gain) * 0.5 for sign in (-1.0, 1.0))
    np.testing.assert_array_equal(gain * z, exact)
    return {
        "memory": gain * z,
        "unscaled": z,
        "positive": np.maximum(gain, 0) * z,
        "expanded": exact,
    }, filtered


def link(mask, response, seed, group):
    args = transmit(mask, response, seed)
    received, gain = decode(*args)
    weight = gain[args[0][mask]]
    return received, [
        *np.bincount(args[0][mask], minlength=4).tolist(),
        int((weight < 0).sum()),
        int((weight == 0).sum()),
        int((weight > 0).sum()),
    ]


def trial(seed, group, trained, n=256):
    v = k.trial(seed, group, trained, n, link)
    info = v["info"]
    assert info["later_memory"] == info["later_expanded"]
    return v


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * j, j, trained) for j in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
