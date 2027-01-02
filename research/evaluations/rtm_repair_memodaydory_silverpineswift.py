"""Bound direct compression error and replay only public evidence on fallback."""

import json

import numpy as np
import rtm_repair_memodaydory_pinewoodskua as u
from rtm_repair_memodaydory_pinewoodskua import a

SEEDS = range(326901001, 326901009)


def train(first, coef, n=8):
    return u.train(first, coef, n)


def routes():
    return u.routes()


def forward(*args, **kw):
    return u.forward(*args, **kw)


PAD = 1e-11
DUMMY = (None, None, np.full((20, 4), 0.25))


class Top:
    def __init__(self, p, ar, w, k):
        self.k = k
        self.seed = p.copy()
        self.ar = bytes(int(row[2]) for row in ar)
        self.w = w
        self.logs = []
        self.fold(self.start().p, 0.0)

    def start(self):
        return a.Adjust(self.seed, [(None, None, b) for b in self.ar], self.w, "adjust")

    def fold(self, p, err):
        mass = p.sum((1, 2, 3))
        order = np.argsort(-mass, kind="stable")
        self.head = order[: self.k].astype(np.uint8)
        ix = np.sort(order[self.k :])
        self.kept = p[self.head]
        self.rest = p[ix].sum(0)
        tail = mass[ix].sum()
        self.mix = mass[ix] / tail if tail > 0 else np.full(len(ix), 1.0 / len(ix))
        loss = 0.5 * abs(p[ix] - self.mix[:, None, None, None] * self.rest).sum()
        assert loss <= tail * (1 - self.mix @ self.mix) + PAD
        self.before = min(1.0, float(err + PAD))
        self.after = min(1.0, float(self.before + loss))

    def expand(self):
        h = self.start()
        h.p[self.head] = self.kept
        h.p[np.delete(np.arange(9), self.head)] = (
            self.mix[:, None, None, None] * self.rest
        )
        for s in self.logs[-2:]:
            h.history.append(2 * int(np.unpackbits(np.frombuffer(s, "u1", 2))[10]) - 1)
        return h

    @staticmethod
    def record(row, mask):
        a1, i = np.unique(np.asarray(row[3], dtype="<f8"), axis=0, return_inverse=True)
        assert a1.shape[1] == 2 and i.size == 10 and np.asarray(mask).size == 10
        return (
            np.packbits(np.r_[np.ravel(mask), bool(row[6])]).tobytes()
            + i.astype("u1").tobytes()
            + a1.tobytes()
        )

    @staticmethod
    def unpack(s):
        bits = np.unpackbits(np.frombuffer(s, "u1", 2))
        v = np.frombuffer(s, "<f8", offset=12).reshape(-1, 2)
        like = v[np.frombuffer(s, "u1", 10, 2)]
        return (None, None, None, like, None, None, int(bits[10])), bits[:10].astype(
            bool
        )

    def bytes(self):
        state = sum(z.nbytes for z in (self.head, self.kept, self.rest, self.mix)) + 16
        return [state, self.seed.nbytes + len(self.ar), sum(map(len, self.logs))]

    def see(self, row, mask, pack):
        h = self.expand()
        L = a.d.like(row, mask)
        z = float((h.p * L[None]).sum())
        assert z > PAD
        b = min(1.0, L.max() * self.after / z + PAD)
        bx = min(1.0, L.max() * self.before / z + PAD)
        y = h.see(row, mask, pack)
        ok = np.diff(np.sort(y)[-2:])[0] > 2 * bx + 1e-12 + PAD
        self.replay = 0
        if ok:
            x1, x2, x3 = abs(self.w[4:7])
            df = (
                h.fade
                * 0.5
                * (x1 * np.ptp(L) * self.before + x2 * b + x3 * (b + self.after))
            )
            err = b + df
            self.bound = float(bx)
        else:
            h = self.start()
            for s in self.logs:
                h.see(*self.unpack(s), DUMMY)
            y = h.see(row, mask, pack)
            self.replay = len(self.logs) + 1
            self.bound = err = 0.0
        self.fold(h.p, err)
        self.logs.append(self.record(row, mask))
        return y


class Verify:
    def __init__(self, p, ar, models, bank):
        self.top = {k: Top(p, ar, models["adjust"], k) for k in (1, 3)}
        self.trace = {str(k): [] for k in self.top}

    def step(self, t, obs, bank, pred):
        for k, obj in self.top.items():
            y = pred["top" + str(k)] = obj.see(*obs)
            prior = bank["adjust"].p
            temp = obj.expand().p
            actual = float(0.5 * abs(y - pred["adjust"]).sum())
            full = float(0.5 * abs(temp - prior).sum())
            marginal = float(0.5 * abs(temp.sum(0) - prior.sum(0)).sum())
            assert (
                a.q.rank(y) == a.q.rank(pred["adjust"]) and actual <= obj.bound + 1e-10
            )
            assert full <= obj.after + 1e-10 and marginal <= obj.before + 1e-10
            self.trace[str(k)].append(
                [
                    obj.replay,
                    obj.bound,
                    actual,
                    obj.before,
                    marginal,
                    obj.after,
                    full,
                    *obj.bytes(),
                ]
            )

    def finish(self, out, rows):
        out["top"] = self.trace
        for k in ("top1", "top3"):
            assert out["scores"][k] == out["scores"]["adjust"]


def run(*args, **kw):
    return u.run(*args, observer=Verify, **kw)


def study(seeds):
    return a.study(
        seeds, train=train, run=run, paths_fn=routes, cls=u.State, execute=forward
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
