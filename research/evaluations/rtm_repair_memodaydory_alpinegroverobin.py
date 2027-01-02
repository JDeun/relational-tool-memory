"""Keep low precision correlations together with a quantitative drift bound."""

import json

import numpy as np
from rtm_repair_memodaydory_blueheathfinch import (
    a,
    classify,
    damage,
    expand,
    h,
    limits,
    m,
    q,
    score,
    transfer,
    transition,
    variant,
    x,
)
from rtm_repair_memodaydory_pineheronchat import init, prepare, votes
from rtm_repair_memodaydory_sandcoastpipit import Hybrid, rebuild, sure

SEEDS = range(303501001, 303501009)


def propagate(alpha, beta, norm, a, b, c):
    u = alpha.max()
    w = abs(beta).max()
    d = np.ptp(alpha) * a / 2 + w * b
    return (
        min(2.0, (u * a + w * b + d) / norm),
        min(0.64, 0.16 * (u * b + w * (a + c) + 2 * d) / norm),
        min(2.0, (u * c + w * b + d) / norm),
    )


class Quant:
    def __init__(self, ar, coef, certain, dtype):
        self.args = (ar, coef, certain)
        self.dtype = dtype
        self.hist = []
        self.count = np.zeros(4, int)
        self.save(expand(init(ar, coef, 40, certain)), (0.0, 0.0, 0.0))

    def load(self):
        return np.vstack([self.top, np.clip(self.low.astype(float), *limits(self.top))])

    def save(self, z, bounds):
        self.top = z[:3].copy()
        self.low = z[3].astype(self.dtype)
        a, b, c = bounds
        self.radius = (a, b, min(2.0, c + abs(z[3] - self.load()[3]).sum()))

    def ask(self, masks, pre):
        self.v = self.load()
        self.p, dup = votes(self.v, masks, pre)
        scores = self.p.max(2).sum(1)
        self.margin = sum(self.radius[:2])
        self.refresh = not sure(scores[[0, 2]] if dup else scores, self.margin)
        if self.refresh:
            self.v = rebuild(*self.args, self.hist)
            self.p, _ = votes(self.v, masks, pre)
            self.count[0] += 1
        return q.rank(self.p.max(2).sum(1))

    def see(self, row, mask, pack):
        if not self.refresh and not sure(self.p[row[2], row[7][1]], self.margin):
            self.v = rebuild(*self.args, self.hist)
            self.refresh = True
            self.count[1] += 1
        y, z, beta, norm = transition(self.v, row, mask, pack)
        if self.refresh:
            self.count[2] += len(self.hist)
            bounds = (0.0, 0.0, 0.0)
        else:
            self.count[3] += 1
            bounds = propagate(row[3].mean(1), beta, norm, *self.radius)
        self.hist.append((row, mask, pack))
        self.save(z, bounds)
        del self.p, self.v
        return y, (
            self.top.tobytes(),
            y.tobytes(),
            self.low.tobytes(),
            self.radius,
            self.refresh,
        )


def replay(ar, coef, certain, entries):
    gate = Quant(ar, coef, certain, np.float16)
    trace = []
    for row, mask, pack, _, _, masks, pre in entries:
        gate.ask(masks, pre)
        trace.append(gate.see(row, mask, pack)[1])
    return trace


def run(seed, k, kind, interrupt, coef, flips):
    events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
    ar, logs = transfer(events, k % 2, flips)
    gates = [Quant(ar, coef, False, t) for t in (np.float16, np.float32)] + [
        Hybrid(ar, coef, False)
    ]
    exact = expand(init(ar, coef, 40))
    entries = []
    error = largest = 0.0
    for event in events:
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        ids = [b.ask(masks, pre) for b in gates]
        i = ids[0]
        ref, _ = votes(exact, masks, pre)
        assert len(set(ids)) == 1 and i == q.rank(ref.max(2).sum(1))
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        direct, exact, _, _ = transition(exact, row, mask, pack)
        pred = {}
        for tag, b in zip(("memory", "fp32", "hybrid"), gates, strict=True):
            y, state = b.see(row, mask, pack)
            pred[tag] = y
            assert q.rank(y) == q.rank(direct)
            if tag == "memory":
                snap = state
                largest = max(largest, float(abs(y - direct).sum() / 2))
            diff = abs((b.load() if tag != "hybrid" else expand(b.s)) - exact)
            actual = (diff[0].sum(), diff[1:3].sum(), diff[3].sum())
            error = max(
                error,
                max(
                    float(u - v)
                    for u, v in zip(actual[: len(b.radius)], b.radius, strict=True)
                ),
            )
            assert error < 1e-10
        pred["direct"] = direct
        entries.append((row, mask, pack, pred, snap, masks, pre))
    out, _ = score(
        [(logs, entries)], {k: (0, k) for k in ("memory", "direct", "fp32", "hybrid")}
    )
    clean = [(u, y ^ int(f), b) for (u, y, b), f in zip(ar, flips, strict=True)]
    before = [e[4] for e in entries]
    good = replay(clean, coef, True, entries)
    assert before == replay(ar, coef, False, entries) and good == replay(
        clean, coef, True, entries
    )
    changes = sum(
        q.rank(np.frombuffer(u[1])) != q.rank(np.frombuffer(v[1]))
        for u, v in zip(before, good, strict=True)
    )
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=classify(flips),
        error=error,
        revised=changes,
        precision=[b.count.tolist() for b in gates],
        largest=largest,
    )
    return out


def study(seeds):
    first = seeds[0]
    fit = m.fit(first + 50000)
    batches = [
        [
            run(
                first + i,
                k,
                q.u.KINDS[(i + k) % 4],
                (i + k) % 8 >= 4,
                fit[1],
                damage(first + i, k, variant(first, k, i)),
            )
            for k in range(8)
        ]
        for i in range(8)
    ]
    return {
        "version": a.version(),
        "batches": batches,
        "fit": [v.tolist() for v in fit],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
