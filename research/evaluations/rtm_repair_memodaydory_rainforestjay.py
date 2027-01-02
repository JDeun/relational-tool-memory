"""Intervene on four previous writes, then isolate the transported distribution."""

import json
from copy import deepcopy

import numpy as np
import rtm_repair_memodaydory_frostcovekite as f

SEEDS = range(334301001, 334301009)
KEYS = ("memory", "current", "bare", "last")
TAGS = ("memory", "original")
STOPS = (4, 8, 12, 16)


def previous(ref, seq, stop, begin):
    states = {key: deepcopy(ref[begin]) for key in KEYS}
    states["bare"].control = 0.0
    for j in range(begin, stop):
        for key, u in states.items():
            assert u.history == ref[j].history
            u.h = ref[j].h.copy()
            if key == "current" or (key == "last" and j == stop - 1):
                u.h.fill(0)
            u.see(*seq[j][:3])
            if key == "bare":
                assert u.ratio == 0.0
            if key == "memory":
                assert np.array_equal(u.p, ref[j + 1].p) and np.array_equal(
                    u.h, ref[j + 1].h
                )
    p = states["memory"].p
    assert all(u.history == ref[stop].history for u in states.values())
    return states, [float(0.5 * abs(states[k].p - p).sum()) for k in KEYS[1:]] + [
        float(0.5 * abs(states["current"].p - states["bare"].p).sum())
    ]


def standard(g, obs):
    g.control = 0.0
    g.h.fill(0)
    y = g.see(*obs)
    assert g.ratio == 0.0
    return y


def measure(seq, tag, p, ar, models):
    ref = [f.fresh(tag, p, ar, models)]
    for entry in seq:
        clone = deepcopy(ref[-1])
        pred = clone.see(*entry[:3])
        assert np.array_equal(pred, entry[3][tag])
        ref.append(clone)
    distances = []
    forecasts = []
    for stop in STOPS:
        states, delta = previous(ref, seq, stop, stop - 4)
        distances.append(delta)
        # Negative control. Override only the distribution for all three controls.
        same = {k: deepcopy(u) for k, u in states.items() if k != "memory"}
        for u in same.values():
            u.p = states["memory"].p.copy()
        for j in range(stop, stop + 4):
            obs = seq[j][:3]
            pred = {k: standard(u, obs) for k, u in states.items()}
            now = states["memory"]
            gold = f.a.snapshot(now, pred["memory"], now.h)
            for u in same.values():
                value = standard(u, obs)
                assert f.a.snapshot(u, value, u.h) == gold
            pred["direct"] = pred["memory"]
            forecasts.append((j, obs[0], pred))
    return distances, forecasts


class Blocks:
    def __init__(self):
        self.traces = {}

    def evaluate(self, seq, t, p, ar, models):
        result = {}
        for tag in TAGS:
            distances, self.traces[tag] = measure(seq, tag, p, ar, models)
            result[tag] = {"tv": distances}
        return result

    def summarize(self, out):
        for tag in TAGS:
            trace = self.traces[tag]
            assert [j for j, _, _ in trace] == list(range(4, 20))
            routes = {k: (0, k) for k in trace[0][2]}
            rows = [
                f.a.q.v.c.record([(row, pred)], routes, False, j)
                for j, row, pred in trace
            ]
            windows = {
                "first": rows[::4],
                "rest": [v for j, v in enumerate(rows) if j % 4],
                "full": rows,
            }
            for name, part in windows.items():
                out["detail"][tag][name] = f.a.q.a.summary(part, tuple(routes))


def run(*args, **kw):
    blocks = Blocks()
    return f.run(*args, inspector=blocks.evaluate, finalize=blocks.summarize, **kw)


def study(seeds):
    return f.a.model.study(
        seeds,
        train=f.e.train,
        run=run,
        paths_fn=lambda: f.PATHS,
        cls=f.e.State,
        execute=f.e.forward,
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
