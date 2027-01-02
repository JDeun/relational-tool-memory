"""Reallocate probability precision to the nine signed internal writes."""

import json

import numpy as np
import rtm_repair_memodaydory_olivecliffskua as c
import rtm_repair_memodaydory_pinewoodskua as u
from rtm_repair_memodaydory_oakmosschat import source
from rtm_repair_memodaydory_olivecliffskua import State, a, forward, routes
from rtm_repair_memodaydory_smallcoastlark import encode

SEEDS = range(329101001, 329101009)
TAGS = ("memory", "newcalc", "disable", "calculator")
MODES = ("mixed", "low", "medium")


def train(first, coef, n=8):
    return c.train(first, coef, n)


def readbytes(data):
    q = np.zeros((len(data), 4), "u1")
    q[:, -data.shape[1] :] = data
    return q.view("<f4").astype(float).ravel()


def pack(x, n, signed=False):
    a1 = np.asarray(x, dtype="<f4").ravel()
    data = a1.view("u1").reshape(-1, 4)[:, 4 - n :].copy() if signed else encode(x, n)
    bits = a1.view("<u4")
    shift = 8 * (4 - n)
    cut = (bits >> shift) << shift
    if not signed:
        cut[(x.ravel() > 0) & (cut == 0)] = 1 << shift
    assert np.array_equal(readbytes(data), cut.view("<f4").astype(float))
    return data


class Slot:
    def __init__(self, p, ar, models, key, scheme):
        w, m, r = routes()[key]
        self.layer = State(p, ar, models["adjust"], models[w], m, r)
        self.shape = self.layer.h.shape
        self.write = key == "memory"
        self.n = 2 if scheme == "low" else 3
        self.prefix = 2 if scheme == "mixed" else self.n
        self.save()

    def save(self):
        p = self.layer.p.reshape(9, 40)
        self.encoded = [pack(p[:, :4], self.prefix), pack(p[:, 4:], self.n)]
        if self.write:
            self.encoded.append(pack(self.layer.h, self.n, True))
        self.layer.p = self.layer.h = None

    def see(self, obs):
        left, right = self.encoded[:2]
        q = np.column_stack(
            (readbytes(left).reshape(9, 4), readbytes(right).reshape(9, 36))
        )
        self.layer.p = q.reshape(9, 2, 10, 2) / q.sum()
        self.layer.h = (
            readbytes(self.encoded[2]).reshape(self.shape)
            if self.write
            else np.zeros(self.shape)
        )
        y = self.layer.see(*obs)
        self.save()
        return y

    def snap(self, y):
        return (
            tuple(v.tobytes() for v in self.encoded),
            tuple(self.layer.history),
            y.tobytes(),
        )


class Packed:
    def __init__(self, p, ar, coef, flips, models):
        self.ar, self.coef, self.flips, self.models = ar, coef, flips, models
        self.states = {(k, m): Slot(p, ar, models, k, m) for k in TAGS for m in MODES}
        self.stats = {
            k + "_" + m: [sum(x.nbytes for x in s.encoded), 0, 0.0]
            for (k, m), s in self.states.items()
        }
        self.history = []
        self.obs = []

    def step(self, t, obs, bank, pred):
        self.obs.append(obs)
        for (key, mode), s in self.states.items():
            tag = key + "_" + mode
            y = pred[tag] = s.see(obs)
            z = self.stats[tag]
            assert z[0] == sum(x.nbytes for x in s.encoded)
            z[1] += int(a.q.rank(y) != a.q.rank(pred[key]))
            z[2] = max(z[2], float(0.5 * abs(y - pred[key]).sum()))
            if (key, mode) == ("memory", "mixed"):
                self.history.append(s.snap(y))

    def replay(self, flag):
        ar = source(self.ar, self.flips) if flag else self.ar
        p = a.initial(ar, self.coef, flag)
        state = Slot(p, ar, self.models, "memory", "mixed")
        return [state.snap(state.see(obs)) for obs in self.obs]

    def finish(self, out, rows):
        first = self.replay(True)
        assert self.history == self.replay(False) and first == self.replay(True)
        out["packed"] = self.stats
        out["slot_revision"] = sum(
            a.q.rank(np.frombuffer(old[-1])) != a.q.rank(np.frombuffer(new[-1]))
            for old, new in zip(self.history, first, strict=True)
        )


def run(seed, k, kind, interrupt, coef, flips, models, **kw):
    def monitor(p, ar, models, bank):
        return Packed(p, ar, coef, flips, models)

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
