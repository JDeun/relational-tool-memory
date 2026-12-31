"""Certify the observed answer from the update after skipping a candidate."""

import json

import numpy as np
from rtm_repair_memodaydory_alpinegroverobin import (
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

SEEDS = range(308301001, 308301009)


from rtm_repair_memodaydory_alpinegroverobin import propagate
from rtm_repair_memodaydory_blueheathfinch import visible
from rtm_repair_memodaydory_forestbankauk import Quick, common, six, skip


class Late(Quick):
    def __init__(self, ar, coef, certain):
        super().__init__(ar, coef, certain, "memory")
        self.used = np.zeros(4, int)

    def ask(self, masks, pre):
        self.v = self.load()
        self.margin = sum(self.radius[:2])
        self.refresh = False

        def one(i):
            self.used[0] += 1
            return q.j.votes(pre[2][:, i : i + 1], pre[4], visible(self.v, masks[i]))[
                0, :, :4
            ]

        last = one(2)
        if common(last, self.margin):
            self.used[1] += 1
            return 0
        first = one(0)
        p = np.stack([first, first, last])
        scores = p.max(2).sum(1)
        i = q.rank(scores)
        if sure(scores[[0, 2]], self.margin):
            return i
        self.used[2] += 1
        if six(p, masks, pre, i, 2 - i, *self.radius[:2]):
            return i
        self.refresh = True
        self.count[0] += 1
        self.v = rebuild(*self.args, self.hist)
        i, n = skip(self.v, masks, pre)
        self.used[0] += n
        return i

    def see(self, row, mask, pack):
        y, z, beta, norm = transition(self.v, row, mask, pack)
        self.observed = y * norm
        if not self.refresh and not sure(self.observed, self.margin):
            self.v = rebuild(*self.args, self.hist)
            self.count[1] += 1
            self.used[3] += 1
            self.refresh = True
            y, z, beta, norm = transition(self.v, row, mask, pack)
        if self.refresh:
            self.count[2] += len(self.hist)
            bounds = (0.0, 0.0, 0.0)
        else:
            self.count[3] += 1
            bounds = propagate(row[3].mean(1), beta, norm, *self.radius)
        self.hist.append((row, mask, pack))
        self.save(z, bounds)
        del self.v
        return y, (
            self.top.tobytes(),
            y.tobytes(),
            self.low.tobytes(),
            self.radius,
            self.refresh,
        )


def replay(ar, coef, certain, entries):
    gate = Late(ar, coef, certain)
    trace = []
    for row, mask, pack, _, _, masks, pre in entries:
        gate.ask(masks, pre)
        trace.append(gate.see(row, mask, pack)[1])
    return trace


def run(seed, k, kind, interrupt, coef, flips):
    events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
    ar, logs = transfer(events, k % 2, flips)
    tags = ("memory", "both")
    gates = [Late(ar, coef, False), Quick(ar, coef, False, "memory")]
    residual = 0.0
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
        check = votes(gates[0].v, masks, pre)[0][i, row[7][1]]
        direct, exact, _, _ = transition(exact, row, mask, pack)
        pred = {}
        for tag, b in zip(tags, gates, strict=True):
            y, state = b.see(row, mask, pack)
            pred[tag] = y
            assert q.rank(y) == q.rank(direct)
            if tag == "memory":
                residual = max(residual, float(abs(b.observed - check).max()))
                assert residual < 1e-10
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
    out, _ = score([(logs, entries)], {k: (0, k) for k in ("memory", "direct", "both")})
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
        used=gates[0].used.tolist(),
        residual=residual,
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
