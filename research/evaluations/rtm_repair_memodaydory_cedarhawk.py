"""Anytime confirmation of an unknown three-signal response."""

import json

import numpy as np
import rtm_repair_memodaydory_treeplover as t

SEEDS = range(51201001, 51201033)
VALUES = np.array([[t.count(i, k) / t.DEN for k in t.H] for i in t.H])
E = 2 * 7 / 64
INDEP = np.array(
    [
        [E ** (i ^ k).bit_count() * (1 - E) ** (3 - (i ^ k).bit_count()) for k in t.H]
        for i in t.H
    ]
)


def combine(noise):
    return (noise[..., :3] @ np.array([1, 2, 4])) ^ (noise[..., 3] * 7)


def measure(rng, h, n=64):
    noise = (rng.random((len(h), n, 4)) < 0.125).astype(int)
    return h[:, None] ^ (noise @ np.array([1, 2, 4, 7]))


def stop(x, law):
    scores = np.cumsum(np.log(law)[x], axis=1)
    ordered = np.sort(scores, axis=2)
    passed = ordered[:, :, -1] - ordered[:, :, -2] >= np.log(700)
    seen = passed.any(1)
    idx = np.where(seen, passed.argmax(1), x.shape[1] - 1)
    pred = scores[np.arange(len(idx)), idx].argmax(1)
    return np.where(seen, pred, -1), idx + 1


def trial(seed):
    rng = np.random.default_rng(seed)
    h = np.repeat(np.arange(8), 64)
    x = measure(rng, h)
    copied = np.repeat(measure(rng, h, 16), 4, axis=1)
    modes = {
        "full": (x, VALUES),
        "separate": (x, INDEP),
        "copied": (copied, VALUES),
        "by_event": (copied[:, ::4], VALUES),
    }
    out = {}
    for key, (raw, law) in modes.items():
        answer, steps = stop(raw, law)
        used = (steps + 3) // 4 if key == "copied" else steps
        delivered = (
            np.where(answer < 0, 64, steps * 4 - 3) if key == "by_event" else steps
        )
        totals = [
            int(v.sum())
            for v in (
                answer == h,
                (answer >= 0) & (answer != h),
                answer < 0,
                delivered,
                used,
            )
        ]
        out[key] = totals
    return out


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
