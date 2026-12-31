"""Certify low precision direct filtering by the range of log ratios."""

import json

import numpy as np
import rtm_repair_memodaydory_pinewoodskua as u
from rtm_repair_memodaydory_pinewoodskua import a

SEEDS = range(328901001, 328901009)


def train(first, coef, n=8):
    return u.train(first, coef, n)


def routes():
    return u.routes()


def forward(*args, **kw):
    return u.forward(*args, **kw)


from rtm_repair_memodaydory_silverpineswift import DUMMY, PAD, Top


def width(p, q):
    assert np.array_equal(p > 0, q > 0) and min(p.min(), q.min()) >= 0
    keep = p > 0
    return float(np.ptp(np.log(p[keep]) - np.log(q[keep])))


def encode(p, n):
    assert n in (2, 3, 4)
    a1 = (
        np.ascontiguousarray(p, dtype="<f4")
        .reshape(-1)
        .view("u1")
        .reshape(-1, 4)[:, 4 - n :]
        .copy()
    )
    a1[(p.ravel() > 0) & ~a1.any(1), 0] = 1
    return a1


def decode(raw):
    data = np.zeros((360, 4), "u1")
    data[:, -raw.shape[1] :] = raw
    q = data.view("<f4").astype(float).reshape(9, 2, 10, 2)
    return q / q.sum()


def exact(h, row, mask, pack):
    if float((h.p * a.d.like(row, mask)[None]).sum()) <= 0:
        raise ValueError("impossible observation under the exact prior")
    return h.see(row, mask, pack)


def accepted(y, r):
    top, next_best = np.sort(y)[-2:][::-1]
    return bool(np.log(top) - np.log(next_best + 1e-12 + PAD) > r)


class Packed(Top):
    def fold(self, p, err):
        self.raw = encode(p, self.k)
        self.spread = float(err + width(p, decode(self.raw)) + PAD)

    def expand(self):
        h = self.start()
        h.p = decode(self.raw)
        h.history.extend(
            2 * int(np.unpackbits(np.frombuffer(s, "u1", 2))[10]) - 1
            for s in self.logs[-2:]
        )
        return h

    def bytes(self):
        return [
            self.raw.nbytes + 8,
            self.seed.nbytes + len(self.ar),
            sum(map(len, self.logs)),
        ]

    def see(self, row, mask, pack):
        h = self.expand()
        likelihood = a.d.like(row, mask)
        z = float((h.p * likelihood[None]).sum())
        self.tiny = int(z <= PAD)
        ok = False
        if not self.tiny:
            y = h.see(row, mask, pack)
            ok = accepted(y, self.spread)
        self.replay = 0
        if ok:
            self.bound = float(np.tanh(self.spread / 4))
            x, b, c = abs(self.w[4:7])
            err = self.spread + 2 * self.bound * (x * np.ptp(likelihood) + b + 2 * c)
        else:
            h = self.start()
            for record in self.logs:
                exact(h, *self.unpack(record), DUMMY)
            y = exact(h, row, mask, pack)
            err = self.bound = 0.0
            self.replay = len(self.logs) + 1
        self.fold(h.p, err)
        self.logs.append(self.record(row, mask))
        return y


class Compare:
    def __init__(self, p, ar, models, bank):
        self.active = {"head3": Top(p, ar, models["adjust"], 3)}
        self.active.update(
            {"bits" + str(8 * n): Packed(p, ar, models["adjust"], n) for n in (2, 3, 4)}
        )
        self.rows = {k: [] for k in self.active}

    def step(self, t, obs, bank, pred):
        for k, o in self.active.items():
            y = pred[k] = o.see(*obs)
            ref = bank["adjust"].p
            got = o.expand().p
            tv = float(0.5 * abs(ref - got).sum())
            ans = float(0.5 * abs(y - pred["adjust"]).sum())
            assert a.q.rank(y) == a.q.rank(pred["adjust"]) and ans <= o.bound + 1e-10
            if isinstance(o, Packed):
                observed = width(got, ref)
                assert (
                    observed <= o.spread + 1e-9 and tv <= np.tanh(o.spread / 4) + 1e-10
                )
            else:
                assert tv <= o.after + 1e-10
                observed = 0.0
            self.rows[k].append(
                [
                    o.replay,
                    getattr(o, "tiny", 0),
                    ans,
                    tv,
                    observed,
                    getattr(o, "spread", 0.0),
                    *o.bytes(),
                ]
            )

    def finish(self, out, rows):
        out["compressed"] = self.rows
        for k in self.active:
            assert out["scores"][k] == out["scores"]["adjust"]


def run(*args, **kw):
    return u.run(*args, observer=Compare, **kw)


def study(seeds):
    return a.study(
        seeds, train=train, run=run, paths_fn=routes, cls=u.State, execute=forward
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
