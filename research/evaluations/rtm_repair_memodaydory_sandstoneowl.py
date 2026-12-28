"""Match realized expenditure and the number of schedules selected on fresh devices."""

import json

import numpy as np
import rtm_repair_memodaydory_yarrowhawk as y

h = y.h
SEEDS = range(75301001, 75301013)


def build(w, param, rate, idx, adaptive):
    k, b = divmod(idx, 2)
    i = np.arange(8)[:, None]
    j = (i + np.arange(4)) % 4
    size = np.where(i < 4, k, 4 - k)
    force = j >= size
    fallback = 1 + (i + j - size + (b if not adaptive else 0)) % 2
    plan = np.broadcast_to(np.where(force, fallback, 0), w.action.shape).copy()
    if adaptive:
        for tick in range(8):
            if not force[tick].any():
                continue
            v = y.values(w, plan, param, rate, tick, "output" if b else "cause")
            side = np.where(
                v[:, :, 1] == v[:, :, 2], fallback[tick], v[:, :, 1:].argmax(2) + 1
            )
            plan[:, tick] = np.where(force[tick], side, 0)
    assert np.all((plan != 0).sum((1, 2)) == 16)
    return plan


def choose(w, param, rate, adaptive):
    options = [build(w, param, rate, i, adaptive) for i in range(10)]
    return y.select(w, param, options)


def trial(seed):
    rng = np.random.default_rng(seed)
    param, rate = y.train(rng)
    selection = h.draw(rng, 256)
    i, j = [choose(selection, param, rate, k) for k in (False, True)]
    out = []
    for mode in range(10):
        w = h.draw(rng, 128, mode)
        plans = {
            "fixed": build(w, param, rate, i, False),
            "adaptive": build(w, param, rate, j, True),
            "fallback": build(w, param, rate, j - j % 2, False),
        }
        out.append(y.assess(w, param, plans))
    return {"chosen": [i, j], "env": out}


def study(seeds=SEEDS):
    return [trial(n) for n in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
