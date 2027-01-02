"""Prefix reuse and a certified request shortcut with a one-table dense reference."""

import json

import numpy as np
from rtm_repair_memodaydory_maplehilltern import (
    MASK,
    MASS,
    Filter,
    a,
    base,
    classify,
    compress,
    d,
    damage,
    grade,
    h,
    m,
    mix,
    own,
    q,
    read,
    transfer,
    variant,
    x,
)

SEEDS = range(296301001, 296301009)


class Tree(base.Filter):
    def __init__(self, archive, coef, certain=False):
        self.err = 0.0
        self.coef = coef
        self.signs = []
        self.ref = None
        active = [tuple(row) for row in (MASK[:1] if certain else MASK)]
        level = {(): (compress(m.initial()), 1.0)}
        self.count = 0
        for j, (table, y, bit) in enumerate(archive):
            self.signs.append(bit)
            change = d.match(self.signs)
            nodes = {}
            for key in active:
                code = key[: j + 1]
                if code in nodes:
                    continue
                prior, weight = level[code[:-1]]
                z = prior * table[y ^ int(code[-1])][0][:, base.LABEL]
                scale = z.sum()
                assert scale > 0
                nodes[code] = (
                    base.propagate(prior, z / scale, change, coef),
                    weight * scale,
                )
                self.count += 1
            level = nodes
        assert self.count == (4 if certain else 17)
        self.b = [level[key][0] for key in active]
        weights = MASS[: len(active)] * np.array([level[key][1] for key in active])
        self.w = weights / weights.sum()

    def update(self, obs, bit):
        self.signs.append(bit)
        sign = d.match(self.signs)
        for j, b in enumerate(self.b):
            p = b * obs[:, base.LABEL]
            norm = p.sum()
            self.w[j] *= norm
            self.b[j] = base.propagate(b, p / norm, sign, self.coef)
        self.w /= self.w.sum()


def bounded(tree, pre, masks):
    order = np.argsort(-tree.w, kind="stable")

    def piece(ids):
        weights = tree.w[ids]
        g = base.marginal(mix(weights, [tree.b[i] for i in ids]))
        return weights.sum() * x.forecast(g / weights.sum(), masks, pre[2], pre[4])

    top = piece(order[:4])
    scores = np.sort(top.sum(0).max(2).sum(1))
    rem = tree.w[order[4:]].sum()
    if scores[-1] - scores[-2] > rem + 1e-10:
        return x.select(top), None
    full = top + piece(order[4:])
    return x.select(full), full


def replay(z, coef, trace, certain):
    state = Tree(z, coef, certain)
    frames = []
    for row, mask, pack, _, _, masks, tabs, pool, idx in trace:
        p = x.forecast(state.prior(), masks, tabs, pool)
        ans = own.answer(p, idx, row[7][1])
        state.update(d.like(row, mask), row[6])
        frames.append(state.snapshot(ans))
    return frames


def run(seed, k, kind, interrupt, coef, flips):
    events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
    archive, logs = transfer(events, k % 2, flips)
    state = Tree(archive, coef)
    ref = Filter(archive, coef, "memory")
    trace = []
    early = 0
    for event in events:
        state.check(state.b, ref.b)
        state.check(state.w, ref.w)
        gm = state.prior()
        masks = q.bits(event)
        pre = q.tools.prepare(event, x.law(k % 2), gm.sum(0))
        p = x.forecast(gm, masks, pre[2], pre[4])
        alt = x.forecast(m.marginal(mix(ref.v, ref.ref)), masks, pre[2], pre[4])
        state.check(p, alt)
        i = x.select(p)
        idx, full = bounded(state, pre, masks)
        assert i == idx == x.select(alt)
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        obs = d.like(row, mask)
        ans = own.answer(p, i, row[7][1])
        if full is None:
            early += 1
            joint = gm * obs
            short = read(joint / joint.sum(), mask, pack)
        else:
            state.check(p, full)
            short = own.answer(full, i, row[7][1])
        direct = read(ref.advance([obs] * 6, row[6]), mask, pack)
        state.update(obs, row[6])
        state.check(state.b, ref.b)
        state.check(state.w, ref.w)
        state.check(ans, direct)
        state.check(ans, short)
        assert q.rank(ans) == q.rank(direct) == q.rank(short)
        trace.append(
            (
                row,
                mask,
                pack,
                {"memory": ans, "direct": direct, "bounded": short},
                state.snapshot(ans),
                masks,
                pre[2],
                pre[4],
                i,
            )
        )
    out = grade({"memory": (archive, logs, trace)})
    fixed = [(t, y ^ int(e), b) for (t, y, b), e in zip(archive, flips, strict=True)]
    good = replay(fixed, coef, trace, True)
    before = [z[4] for z in trace]
    assert (
        replay(archive, coef, trace, False) == before
        and replay(fixed, coef, trace, True) == good
    )
    revised = sum(
        q.rank(np.frombuffer(u[-1])) != q.rank(np.frombuffer(v[-1]))
        for u, v in zip(good, before, strict=True)
    )
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=classify(flips),
        error=max(state.err, ref.err),
        revised=revised,
        early=early,
        calls=40 - early,
        nodes=state.count,
    )
    return out


def batch(first, i, coef):
    return [
        run(
            first + i,
            k,
            q.u.KINDS[(i + k) % 4],
            (i + k) % 8 >= 4,
            coef,
            damage(first + i, k, variant(first, k, i)),
        )
        for k in range(8)
    ]


def study(seeds):
    assert len(seeds) == 8 and list(seeds) == list(range(seeds[0], seeds[0] + 8))
    fit = m.fit(seeds[0] + 50000)
    reports = [batch(seeds[0], i, fit[1]) for i in range(8)]
    return {
        "version": a.version(),
        "batches": reports,
        "fit": [v.tolist() for v in fit],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
