"""Rebuild or invalidate dormant writes across a correction and withdrawal."""

import copy
import json

import numpy as np
import rtm_repair_memodaydory_olivecliffskua as c
import rtm_repair_memodaydory_pinewoodskua as u
from rtm_repair_memodaydory_oakmosschat import source
from rtm_repair_memodaydory_olivecliffskua import State, a, forward, routes

SEEDS = range(328701001, 328701009)
TURN = (8, 12, 16)
BRANCH = ("renew", "stale", "wipe", "unchanged", "value", "current", "fixed7")
TAGS = ("memory", "newcalc", "adjust")


def train(first, coef, n=8):
    return c.train(first, coef, n)


def active(t):
    return float(t not in TURN and t + 1 not in TURN)


def step(s, t, obs):
    if isinstance(s, State):
        s.force = active(t)
    return s.see(*obs)


def snapshot(s):
    return (
        s.p.tobytes(),
        s.h.tobytes() if isinstance(s, State) else b"",
        tuple(s.history),
    )


class Revisions:
    def __init__(self, p, ar, coef, flips, models):
        self.ar, self.coef, self.flips, self.models = ar, coef, flips, models
        self.prefix = []
        self.versions = {0: self.build(0)}
        self.measures = []

    def build(self, v):
        ar = self.ar if v == 0 else source(self.ar, self.flips)
        p = a.initial(ar, self.coef, v == 2)
        bank = {"adjust": a.Adjust(p, ar, self.models["adjust"], "adjust")}
        for k in TAGS[:2]:
            w, mode, ratio = routes()[k]
            bank[k] = State(p, ar, self.models["adjust"], self.models[w], mode, ratio)
        for t, obs in enumerate(self.prefix):
            for state in bank.values():
                step(state, t, obs)
        return bank

    def step(self, t, obs, bank, pred):
        if t == 8:
            self.versions.update({1: self.build(1), 2: self.build(2)})
        if t in TURN:
            new = 0 if t == 12 else 2
            prior = 2 - new
            checked = self.build(new)
            for tag in TAGS:
                s = self.versions[new][tag]
                assert snapshot(s) == snapshot(checked[tag])
                y = step(copy.deepcopy(s), t, obs)
                z = step(checked[tag], t, obs)
                assert np.array_equal(y, z)
            self.active = new
            self.other = prior
        if t - 1 in TURN:
            now = self.versions[self.active]["memory"]
            old = self.versions[self.other]["memory"]
            self.stale = copy.deepcopy(now)
            self.wipe = copy.deepcopy(now)
            self.stale.h = old.h.copy()
            self.wipe.h = np.zeros_like(now.h)
            assert np.array_equal(now.p, self.stale.p) and np.array_equal(
                now.p, self.wipe.p
            )
            self.measures.append(float(abs(now.h - old.h).max()))
        ans = {
            v: {k: step(s, t, obs) for k, s in states.items()}
            for v, states in self.versions.items()
        }
        if t >= 8 and not any(self.flips):
            assert all(
                snapshot(self.versions[0][k]) == snapshot(self.versions[1][k])
                and np.array_equal(ans[0][k], ans[1][k])
                for k in TAGS
            )
        if t - 1 in TURN or t - 2 in TURN:
            current = ans[self.active]
            vals = [
                current["memory"],
                step(self.stale, t, obs),
                step(self.wipe, t, obs),
                ans[0]["memory"],
                ans[1]["memory"] if self.active else ans[0]["memory"],
                current["newcalc"],
                current["adjust"],
            ]
        else:
            vals = [pred["memory"]] * len(BRANCH)
        pred.update(zip(BRANCH, vals, strict=True))
        self.prefix.append(obs)

    def finish(self, out, rows):
        out["versions"] = [u.points(rows[j + 1 : j + 3], BRANCH) for j in TURN]
        out["movement"] = self.measures


def run(seed, k, kind, interrupt, coef, flips, models, **kw):
    def monitor(p, ar, models, bank):
        return Revisions(p, ar, coef, flips, models)

    return u.run(
        seed,
        k,
        kind,
        interrupt,
        coef,
        flips,
        models,
        **(
            {"observer": monitor, "paths_fn": routes, "cls": State, "execute": forward}
            | kw
        ),
    )


def study(seeds):
    return a.study(
        seeds, train=train, run=run, paths_fn=routes, cls=State, execute=forward
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
