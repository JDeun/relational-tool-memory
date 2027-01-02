"""Shared candidate evaluation and exact shortcuts for a given moment representation."""

import json

import numpy as np
from rtm_repair_memodaydory_blueheathfinch import (
    GROUP,
    Filter,
    a,
    classify,
    compress,
    damage,
    expand,
    h,
    m,
    moments,
    predict,
    q,
    score,
    transfer,
    transition,
    variant,
    visible,
    x,
)

SEEDS = range(302101001, 302101009)


def prepare(event, laws):
    c = q.tools.c
    board, scout, service, _, mask = event
    old = c.l.h.m.recover(board.history)
    bit = c.l.h.m.decode(scout, service.first("same", True)) ^ int(old[scout.cell])
    tabs = q.tools.j.menu(laws, board, scout, bit, mask)
    out, pool = c.l.h.output_map(board)
    return old, bit, tabs, out, pool, None


def votes(v, masks, pre):
    same = np.array_equal(pre[2][:, 0], pre[2][:, 1]) and np.array_equal(
        masks[0], masks[1]
    )

    def one(i):
        return q.j.votes(pre[2][:, i : i + 1], pre[4], visible(v, masks[i]))[0, :, :4]

    first = one(0)
    return np.stack([first, first if same else one(1), one(2)]), int(same)


def advance(s, row, mask, t):
    a, b, d = s[:30].reshape(3, 10)
    skip = s.size == 31 and t > 0 and abs(s[30]) <= 0.68 - 1e-12
    c = a * s[30] if skip else expand(s)[3]
    e, f = row[3].T
    alpha, beta = (e + f) / 2, (e - f) / 2
    mass = alpha * a + beta * np.where(mask, d, b)
    other = np.where(mask, b, d)
    norm = mass.sum()
    fields = [
        mass,
        alpha * b + beta * np.where(mask, c, a),
        alpha * d + beta * np.where(mask, a, c),
    ]
    if s.size == 40:
        fields.append(alpha * c + beta * other)
    post = np.stack(fields) / norm
    z = 0.9 * post + 0.05 * (post[:, GROUP[1]] + post[:, GROUP[2]])
    z[1:3] *= 0.16
    if s.size == 40:
        return z.ravel(), 0
    total = (s[30] * (alpha @ a) if skip else alpha @ c) + beta @ other
    return np.r_[z.ravel(), total / norm], int(skip)


def init(ar, coef, n, certain=False):
    return compress(moments(Filter(ar, coef, "once", certain, False).prior()), n)


def answer(p, row):
    y = p[row[2], row[7][1]]
    return y / y.sum()


def restore(ar, coef, n, entries, certain):
    s = init(ar, coef, n, certain)
    trace = []
    for t, (row, mask, _, _, _, masks, pre) in enumerate(entries):
        p, _ = votes(s[:30].reshape(3, 10), masks, pre)
        y = answer(p, row)
        s, _ = advance(s, row, mask, t)
        trace.append((s.tobytes(), y.tobytes()))
    return trace


def run(seed, k, kind, interrupt, coef, flips):
    paths = []
    counts = []
    error = 0.0
    for n in (31, 40):
        events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
        ar, logs = transfer(events, k % 2, flips)
        s = init(ar, coef, n)
        ref = s.copy()
        entries = []
        skips = shared = 0
        for t, event in enumerate(events):
            pre = prepare(event, x.law(k % 2))
            masks = q.bits(event)
            p, dup = votes(s[:30].reshape(3, 10), masks, pre)
            shared += dup
            i = q.rank(p.max(2).sum(1))
            alt = predict(expand(ref), masks, pre)
            assert i == q.rank(alt.max(2).sum(1))
            row, known = q.tools.observe(event, pre, i)
            mask = masks[i]
            y = answer(p, row)
            s, skip = advance(s, row, mask, t)
            skips += skip
            pack = q.v.packet(row, known, pre[2])
            direct, z, _, _ = transition(expand(ref), row, mask, pack)
            ref = compress(z, n)
            error = max(
                error,
                float(abs(p - alt).max()),
                float(abs(s - ref).max()),
                float(abs(y - direct).max()),
            )
            assert error < 1e-10 and q.rank(y) == q.rank(direct)
            entries.append(
                (
                    row,
                    mask,
                    pack,
                    {"memory": y, "direct": direct},
                    (s.tobytes(), y.tobytes()),
                    masks,
                    pre,
                )
            )
        paths.append((logs, entries))
        counts.extend([shared, skips])
    routes = {
        "memory": (0, "memory"),
        "direct": (0, "direct"),
        "fixed": (1, "memory"),
        "dense_full": (1, "direct"),
    }
    out, _ = score(paths, routes)
    clean = [(u, y ^ int(f), b) for (u, y, b), f in zip(ar, flips, strict=True)]
    changes = []
    for n, (_, entries) in zip((31, 40), paths, strict=True):
        before = [e[4] for e in entries]
        good = restore(clean, coef, n, entries, True)
        assert before == restore(ar, coef, n, entries, False) and good == restore(
            clean, coef, n, entries, True
        )
        changes.append(
            sum(
                q.rank(np.frombuffer(u[1])) != q.rank(np.frombuffer(v[1]))
                for u, v in zip(before, good, strict=True)
            )
        )
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=classify(flips),
        error=error,
        revised=changes[0],
        other=changes[1],
        shortcuts=counts,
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
