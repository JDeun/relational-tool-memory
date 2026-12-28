"""Drift, independent polarity and a cost-matched three-probe calibration policy."""

import json

import numpy as np
from rtm_repair_memodaydory_smallmartin import reject, signs

SEEDS = range(77101001, 77101017)
KINDS = ("forward", "common", "inhibit", "reset")
MODES = ("stable", "random", "jump", "private")
PLANS = ("early", "periodic", "adaptive")


def draw(rng, kind, mode, n=1024):
    size = (4, 2, n)

    def noise(p):
        return signs(rng, p, size)

    flips = signs(rng, 0.125, (4, 2))
    flips[0] = 1
    if mode != "random":
        flips[:] = 1
    if mode == "jump":
        flips[2] = -1
    polar = signs(rng, 0.5, (1, 2)) * np.cumprod(flips, 0)
    pol = noise(0.5) if mode == "private" else polar[:, :, None]
    known = signs(rng, 0.5, (4, 2, 6))
    refpol = signs(rng, 0.5, known.shape) if mode == "private" else polar[:, :, None]
    refs = known * (known * refpol * signs(rng, 0.1, known.shape))
    s = noise(0.5)
    natural = s * noise(0.2)
    later = s * noise(0.5 if kind == "reset" else 0.075)
    u = noise(0.5)
    do = noise(0.5)
    branch = noise(0.2)
    if kind == "forward":
        response = later * branch * do
    elif kind == "common":
        response = later * branch * u
    else:
        response = later * np.where(branch > 0, u, -do)
    pair = natural * do * response * pol * noise(0.1)
    mask = (rng.random(size) < 0.75) & (rng.random(size) < 0.88)
    return refs, polar, pol, pair * mask


def update(p, y):
    a = p * np.where(y == 1, 0.9, 0.1)
    return a / (a + (1 - p) * np.where(y == 1, 0.1, 0.9))


def plan(refs, key):
    p = np.full(2, 0.5)
    actions = np.zeros((4, 2), int)
    out = []
    for i, row in enumerate(refs):
        p = 0.125 + 0.75 * p
        if key == "early":
            if i == 0:
                for y in row.T:
                    p = update(p, y)
                actions[i] = 6
        else:
            p = update(p, row[:, 0])
            actions[i] = 1
            gain = (np.minimum(p, 1 - p) - 0.1).clip(0).round(12)
            j = i % 2 if key == "periodic" or gain[0] == gain[1] else int(gain.argmax())
            p[j] = update(p[j], row[j, 1])
            actions[i, j] += 1
        out.append(np.where(p.round(12) >= 0.5, 1, -1))
    assert actions.sum() == 12
    return np.array(out), actions


def assess(sample, mode):
    refs, polar, pol, pair = sample
    out = {}
    for key in PLANS:
        pred, actions = plan(refs, key)
        z = pair * pred[:, :, None]
        n = int(np.count_nonzero(z))
        k = int((z < 0).sum())
        wrong = int((pred != polar).sum()) if mode != "private" else None
        slots = int((np.broadcast_to(pol, z.shape) != pred[:, :, None]).sum())
        out[key] = [wrong, n, k, int(reject(n, k)), slots, int(actions.sum())]
    return out


def trial(seed):
    rng = np.random.default_rng(seed)
    return {
        mode: {kind: assess(draw(rng, kind, mode), mode) for kind in KINDS}
        for mode in MODES
    }


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
