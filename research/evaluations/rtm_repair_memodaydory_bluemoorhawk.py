"""Certify selection by cancelling the common part of two decision rules."""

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

SEEDS = range(304301001, 304301009)


def coefficients(pre, masks, i):
    raw = pre[2][:, i] @ pre[4][:4, :4]
    plus, minus = raw.transpose(2, 1, 3, 0)
    w = (plus - minus) / 2
    return np.stack(
        [(plus + minus) / 2, np.where(masks[i], 0.0, w), np.where(masks[i], w, 0.0)],
        axis=2,
    )


def bound(d, a, b):
    return 0.5 * a * np.ptp(d[..., 0, :], axis=-1) + b * np.max(
        abs(d[..., 1:, :]), axis=(-1, -2)
    )


def certify(v, p, masks, pre, i, j, a, b):
    f, g = [coefficients(pre, masks, z) for z in (i, j)]
    assert np.max(abs((g * v[:3]).sum((2, 3)) - p[j])) < 1e-10
    k = np.arange(2)
    best = f[k, p[i].argmax(1)].sum(0)
    base = g[k, p[j].argmax(1)]
    gap = best - base.sum(0)
    excess = p[j] - p[j].max(1, keepdims=True) + bound(g - base[:, None], a, b)
    pad = excess.max(1).sum()
    lower = p[i].max(1).sum() - p[j].max(1).sum() - bound(gap, a, b) - pad
    diff = best - g[0, :, None] - g[1, None, :]
    full = ((diff * v[:3]).sum((-1, -2)) - bound(diff, a, b)).min()
    assert lower <= full + 1e-10
    return bool(lower > 1e-10 if j < i else lower >= -5e-13)


class Tight(Quant):
    def ask(self, masks, pre):
        self.v = self.load()
        self.p, dup = votes(self.v, masks, pre)
        s = self.p.max(2).sum(1)
        i = q.rank(s)
        self.margin = sum(self.radius[:2])
        choices = [0, 2] if dup else [0, 1, 2]
        self.tight = not sure(s[choices], self.margin)
        self.refresh = self.tight and not all(
            certify(self.v, self.p, masks, pre, i, j, *self.radius[:2])
            for j in choices
            if j != i
        )
        if self.refresh:
            self.v = rebuild(*self.args, self.hist)
            self.p, _ = votes(self.v, masks, pre)
            self.count[0] += 1
        return q.rank(self.p.max(2).sum(1))


def replay(ar, coef, certain, entries):
    gate = Tight(ar, coef, certain, np.float16)
    trace = []
    for row, mask, pack, _, _, masks, pre in entries:
        gate.ask(masks, pre)
        trace.append(gate.see(row, mask, pack)[1])
    return trace


def run(seed, k, kind, interrupt, coef, flips):
    events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
    ar, logs = transfer(events, k % 2, flips)
    gates = [
        Tight(ar, coef, False, np.float16),
        Quant(ar, coef, False, np.float16),
        Quant(ar, coef, False, np.float32),
    ]
    checks = np.zeros(7, int)
    exact = expand(init(ar, coef, 40))
    entries = []
    error = largest = 0.0
    for event in events:
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        ids = [b.ask(masks, pre) for b in gates]
        i = ids[0]
        t, u, v = gates
        checks[0] += int(t.tight)
        checks[1] += int(t.tight and not t.refresh)
        checks[2] += int(u.refresh != v.refresh)
        for j, b in enumerate((u, v)):
            if b.refresh:
                alt, dup = votes(b.load(), masks, pre)
                scores = alt.max(2).sum(1)
                delta = np.diff(np.sort(scores[[0, 2]] if dup else scores)[-2:]).item()
                assert delta <= b.margin + 1e-10
                checks[3 + 2 * j + int(delta > 1e-10)] += 1
        ref, _ = votes(exact, masks, pre)
        assert len(set(ids)) == 1 and i == q.rank(ref.max(2).sum(1))
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        direct, exact, _, _ = transition(exact, row, mask, pack)
        pred = {}
        for tag, b in zip(("memory", "fp16", "fp32"), gates, strict=True):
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
        [(logs, entries)], {k: (0, k) for k in ("memory", "direct", "fp16", "fp32")}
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
        tests=checks.tolist(),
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
