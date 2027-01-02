"""Use a common marginal and a six-alternative check for rounded decisions."""

import json

import numpy as np
from rtm_repair_memodaydory_alpinegroverobin import (
    Quant,
    a,
    classify,
    damage,
    expand,
    h,
    init,
    m,
    prepare,
    q,
    rebuild,
    score,
    sure,
    transfer,
    transition,
    variant,
    votes,
    x,
)

SEEDS = range(306301001, 306301009)


from rtm_repair_memodaydory_blueheathfinch import visible
from rtm_repair_memodaydory_bluemoorhawk import bound, coefficients


def six(p, masks, pre, i, j, a, b):
    f, g = [coefficients(pre, masks, z) for z in (i, j)]
    k = np.arange(2)
    best = f[k, p[i].argmax(1)].sum(0)
    picks = p[j].argmax(1)
    base = g[k, picks]
    other = (picks[:, None] + np.arange(1, 4)) % 4
    idx = k[:, None]
    excess = (
        p[j][idx, other]
        - p[j][k, picks, None]
        + bound(g[idx, other] - base[:, None], a, b)
    )
    pad = np.maximum(excess.max(1), 0).sum()
    lower = (
        p[i].max(1).sum() - p[j].max(1).sum() - bound(best - base.sum(0), a, b) - pad
    )
    return bool(lower > 1e-10 if j < i else lower >= -5e-13)


def common(t, margin):
    return (
        t[0].argmax() == t[1].argmax()
        and np.diff(np.sort(t, axis=1)[:, -2:], axis=1).min() > margin + 1e-10
    )


def skip(v, masks, pre):
    def one(i):
        return q.j.votes(pre[2][:, i : i + 1], pre[4], visible(v, masks[i]))[0, :, :4]

    t = one(2)
    if common(t, 0.0):
        return 0, 1
    u = one(0)
    return q.rank(np.stack([u, u, t]).max(2).sum(1)), 2


class Quick(Quant):
    def __init__(self, ar, coef, certain, method):
        super().__init__(ar, coef, certain, np.float16)
        self.method = method
        self.calls = np.zeros(4, int)

    def ask(self, masks, pre):
        self.v = self.load()
        self.p, dup = votes(self.v, masks, pre)
        assert dup
        s = self.p.max(2).sum(1)
        i = q.rank(s)
        self.margin = sum(self.radius[:2])
        self.refresh = not sure(s[[0, 2]], self.margin)
        if self.refresh and self.method == "memory" and i == 0:
            self.calls[0] += 1
            if common(self.p[2], self.margin):
                self.calls[1] += 1
                self.refresh = False
        if self.refresh and self.method != "plain":
            self.calls[2] += 1
            if six(self.p, masks, pre, i, 2 - i, *self.radius[:2]):
                self.calls[3] += 1
                self.refresh = False
        if self.refresh:
            self.v = rebuild(*self.args, self.hist)
            self.p, _ = votes(self.v, masks, pre)
            self.count[0] += 1
        return q.rank(self.p.max(2).sum(1))


def replay(ar, coef, certain, entries):
    gate = Quick(ar, coef, certain, "memory")
    trace = []
    for row, mask, pack, _, _, masks, pre in entries:
        gate.ask(masks, pre)
        trace.append(gate.see(row, mask, pack)[1])
    return trace


def run(seed, k, kind, interrupt, coef, flips):
    events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
    ar, logs = transfer(events, k % 2, flips)
    tags = ("memory", "six", "plain")
    gates = [Quick(ar, coef, False, tag) for tag in tags]
    tables = 0
    exact = expand(init(ar, coef, 40))
    entries = []
    error = largest = 0.0
    for event in events:
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        ids = [b.ask(masks, pre) for b in gates]
        i = ids[0]
        marginal = pre[2].sum(axis=2)
        assert np.max(abs(marginal - marginal[:, :1, :1])) < 1e-13
        ref, dup = votes(exact, masks, pre)
        chosen, n = skip(exact, masks, pre)
        tables += n
        assert dup and len(set(ids)) == 1 and i == chosen == q.rank(ref.max(2).sum(1))
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        direct, exact, _, _ = transition(exact, row, mask, pack)
        pred = {}
        for tag, b in zip(tags, gates, strict=True):
            y, state = b.see(row, mask, pack)
            pred[tag] = y
            assert q.rank(y) == q.rank(direct)
            if tag == "memory":
                snap = state
                largest = max(largest, float(abs(y - direct).sum() / 2))
            diff = abs(b.load() - exact)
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
        [(logs, entries)], {k: (0, k) for k in ("memory", "direct", "six", "plain")}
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
        cheap=[b.calls.tolist() for b in gates],
        tables=tables,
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
