"""Detect a local direction reversal that invalidates transfer from high-margin rows."""

import json

import numpy as np
import rtm_repair_memodaydory_ashwaterjay as i
import rtm_repair_memodaydory_dawnwillowgull as b
from rtm_repair_memodaydory_pineduskfinch import a, d

SEEDS = range(200301001, 200301005)


def segmented(seed, k):
    R, F, law, device = b.w.world(seed, k, 0)
    top = b.w.rows(R)
    reverse = np.ones(R.shape[:2], bool)
    reverse.ravel()[top] = False
    if (seed - 1 + k) % 2:
        reverse = ~reverse
    actual = np.where(reverse[..., None], b.w.swap(law), law)

    def port(target, arm):
        ask = device(target, arm)

        def receive(bits, row):
            return ask(bits ^ reverse.ravel()[row, None], row)

        return receive if target else ask

    return R, F, actual, port


def single(seed, port, arm, take, n, groups):
    gen = b.w.stream(seed, 16 + arm)
    ask = port(True, arm)
    bits = gen.choice([False, True], size=(n, 6))
    effect = ask(bits, gen.choice(take, n)) @ (1.0 - 2.0 * bits) / n
    valid = np.flatnonzero(abs(effect) > np.sqrt(2 * np.log(12 * groups / 0.05) / n))
    return None if len(valid) != 1 else (int(valid[0]), bool(effect[valid[0]] < 0))


def prepare(seed, k, history):
    R, F, law, port = segmented(seed, k)
    top = b.w.rows(R)
    high = np.zeros(R.shape[:2], bool)
    high.ravel()[top] = True
    values = np.sort(R.reshape(-1, R.shape[-1]), axis=1)
    gap = values[:, -1] - values[:, -2]
    bottom = np.argsort(-gap, kind="stable")[8:16]
    hi = single(seed, port, 5, top, 192, 2)
    lo = single(seed, port, 6, bottom, 192, 2)
    global_fit = single(seed, port, 7, np.arange(len(gap)), 384, 1)
    best = single(seed, port, 8, top, 384, 1)
    comp, count = b.monitor(seed, R, port, True)
    _, other = b.w.tables(R, F, history, None)
    for key, decision in (
        ("reference", global_fit),
        ("complete", best),
        ("complement", comp),
    ):
        other[key] = i.model.apply(R, F, history, decision)
    S = np.where(
        high[..., None],
        i.model.apply(R, F, history, hi),
        i.model.apply(R, F, history, lo),
    )

    def score():
        key = b.w.wiring(seed)[0]
        reverse = bool((seed - 1 + k) % 2)
        return [
            int(hi == (key, reverse)),
            int(lo == (key, not reverse)),
            int(best == (key, reverse)),
            int(global_fit == (key, not reverse)),
            int(comp == (key, reverse)),
        ]

    data = [
        0,
        384,
        int(hi is None) + int(lo is None),
        int(hi is not None and hi[1]) + int(lo is not None and lo[1]),
    ]
    diag = [int(hi != lo), int(hi is None), int(lo is None), 2 * count]
    return (S, law, other), {"probe": data, "decisions": diag}, score


def trial(seed, k, trained, n=256):
    return i.study_one(seed, k, trained, n, prepare, 0.35)


def batch(seed):
    trained = a.c.fit(seed + 50)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
