"""Use public error bounds and replay only when a rank is uncertain."""

import json

import numpy as np
from rtm_repair_memodaydory_blueheathfinch import (
    a,
    classify,
    compress,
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

SEEDS = range(302301001, 302301009)


def bound(v, alpha, beta, norm, a, b):
    lo, hi = limits(v)
    radius = np.maximum(hi - v[3], v[3] - lo)
    u = alpha.max()
    w = abs(beta).max()
    delta = (u - alpha.min()) * a / 2 + w * b
    r = min(2 * w, abs(beta) @ radius + w * (a + b))
    return min(2.0, (u * a + w * b + delta) / norm), min(
        0.64, 0.16 * (u * b + w * a + r + 2 * delta) / norm
    )


def sure(scores, margin):
    return margin == 0 or np.diff(np.sort(scores)[-2:]).item() > margin + 1e-10


def rebuild(ar, coef, certain, hist):
    v = expand(init(ar, coef, 40, certain))
    for row, mask, pack in hist:
        v = transition(v, row, mask, pack)[1]
    return v


class Hybrid:
    def __init__(self, ar, coef, certain):
        self.args = (ar, coef, certain)
        self.s = init(ar, coef, 31, certain)
        self.radius = (0.0, 0.0)
        self.hist = []
        self.count = np.zeros(4, int)

    def ask(self, masks, pre):
        self.v = expand(self.s)
        self.p, dup = votes(self.v, masks, pre)
        scores = self.p.max(2).sum(1)
        self.refresh = not sure(scores[[0, 2]] if dup else scores, sum(self.radius))
        if self.refresh:
            self.v = rebuild(*self.args, self.hist)
            self.p, _ = votes(self.v, masks, pre)
            self.count[0] += 1
        return q.rank(self.p.max(2).sum(1))

    def see(self, row, mask, pack):
        if not self.refresh and not sure(self.p[row[2], row[7][1]], sum(self.radius)):
            self.v = rebuild(*self.args, self.hist)
            self.refresh = True
            self.count[1] += 1
        y, z, beta, norm = transition(self.v, row, mask, pack)
        if self.refresh:
            self.count[2] += len(self.hist)
            self.radius = (0.0, 0.0)
        else:
            self.count[3] += 1
            self.radius = bound(self.v, row[3].mean(1), beta, norm, *self.radius)
        self.hist.append((row, mask, pack))
        self.s = compress(z, 31)
        return y, (self.s.tobytes(), y.tobytes(), self.radius, self.refresh)


def replay(ar, coef, certain, entries):
    gate = Hybrid(ar, coef, certain)
    trace = []
    for row, mask, pack, _, _, masks, pre in entries:
        gate.ask(masks, pre)
        trace.append(gate.see(row, mask, pack)[1])
    return trace


def run(seed, k, kind, interrupt, coef, flips):
    events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
    ar, logs = transfer(events, k % 2, flips)
    gate = Hybrid(ar, coef, False)
    exact = expand(init(ar, coef, 40))
    free = init(ar, coef, 31)
    entries = []
    error = largest = 0.0
    for event in events:
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        i = gate.ask(masks, pre)
        ref, _ = votes(exact, masks, pre)
        assert i == q.rank(ref.max(2).sum(1))
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        y, snap = gate.see(row, mask, pack)
        direct, exact, _, _ = transition(exact, row, mask, pack)
        small, z, _, _ = transition(expand(free), row, mask, pack)
        free = compress(z, 31)
        assert q.rank(y) == q.rank(direct)
        diff = abs(expand(gate.s)[:3] - exact[:3])
        error = max(
            error,
            float(diff[0].sum() - gate.radius[0]),
            float(diff[1:].sum() - gate.radius[1]),
        )
        assert error < 1e-10
        largest = max(largest, float(abs(y - direct).sum() / 2))
        entries.append(
            (
                row,
                mask,
                pack,
                {"memory": y, "direct": direct, "small": small},
                snap,
                masks,
                pre,
            )
        )
    out, _ = score([(logs, entries)], {k: (0, k) for k in entries[0][3]})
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
        refresh=gate.count.tolist(),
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
