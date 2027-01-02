"""Forecast audit value through one additional passive observation."""

import json

import numpy as np
import rtm_repair_memodaydory_tigerwren as t

SEEDS = range(57401001, 57401017)
NAMES = ("risk", "single", "pair", "risk2", "single2", "pair2", "random")
ARM = "learned"
LOOK = np.concatenate(
    [t.OUT, *[(t.T * p) @ t.OUT for p in (1 - t.Y, t.Y)]], axis=2
).reshape(16, 12)


def utility(q):
    z = q.reshape(*q.shape[:-1], -1, 4)
    yes = z[..., 2:].sum(-1)
    no = z[..., :2].sum(-1)
    return np.stack(
        [yes**2 / np.maximum(yes + no, 1.0e-20), np.maximum(yes, no), z.max(-1)], -1
    )


def gains(state, long):
    mat = LOOK if long else LOOK[:, :4]

    def apply(z):
        return z.reshape(*z.shape[:2], 16) @ mat

    full = apply(state)
    pos = apply(state * t.A)
    u = utility(pos) + utility(full - pos) - utility(full)
    return u[:, :, 0], u.sum(2)


def plan(state, mode, long=True):
    if mode == 6:
        return np.broadcast_to(np.arange(12) < 3, state.shape[:2])
    first, both = gains(state, long and mode >= 3)
    gain = (first if mode < 3 else both)[:, :, mode % 3]
    idx = np.lexsort((-first[:, :, 0].round(13), -gain.round(13)), axis=1)[:, :3]
    picked = np.zeros(gain.shape, bool)
    np.put_along_axis(picked, idx, True, axis=1)
    return picked


def forecast(rows, mode, fixed=None):
    state = t.start(rows.shape[-2:], ARM)
    trace = []
    for i in range(len(rows) - 1):
        y, a, _, _ = rows[i]
        pre = t.observe(state, ARM, y)
        mask = plan(pre, mode, i < len(rows) - 2) if fixed is None else fixed[i]
        state = t.update(pre, a, mask)
        trace.append((t.pred(pre, ARM), t.pred(state, ARM), mask))
    return [np.stack(col) for col in zip(*trace, strict=True)]


def trial(rows):
    trace = forecast(rows, 0)
    return {
        name: t.grade(rows, forecast(rows, j) if j else trace, trace[-1])
        for j, name in enumerate(NAMES)
    }


def study(seeds=SEEDS):
    def cases(rng):
        return [trial(t.generate(rng, s)) for s in t.LAWS]

    return [cases(np.random.default_rng(s)) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
