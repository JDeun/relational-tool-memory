"""Restore the shared interpretation total inside the physical mass bounds."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_blueheathfinch import (
    BASE,
    Filter,
    a,
    classify,
    compress,
    d,
    damage,
    expand,
    h,
    invert,
    limits,
    m,
    moments,
    move,
    predict,
    q,
    read,
    score,
    transfer,
    transition,
    variant,
    visible,
    x,
)
from rtm_repair_memodaydory_tealpondpipit import Trust, state_step

SEEDS = range(301301001, 301301009)


def restore_total(s):
    a, b, d = s[:30].reshape(3, 10)
    c = s[30]
    v = s[:30].reshape(3, 10)
    start = b * d / np.maximum(a, 1e-300)
    lo, hi = limits(v)
    assert lo.sum() - 1e-10 <= c <= hi.sum() + 1e-10
    gap = c - start.sum()
    edge = hi if gap >= 0 else lo
    delta = edge - start
    factor = 0 if abs(gap) < 1e-15 else gap / delta.sum()
    z = start + np.clip(factor, 0, 1) * delta
    assert abs(z.sum() - c) < 1e-10
    return np.vstack([v, z])


def replay(ar, coef, entries, certain):
    s = compress(moments(Filter(ar, coef, "once", certain, False).prior()), 31)
    trace = []
    for row, mask, pack, _, _ in entries:
        y, z, _, _ = transition(restore_total(s), row, mask, pack)
        s = compress(z, 31)
        trace.append((s.tobytes(), y.tobytes()))
    return trace


def run(seed, k, kind, interrupt, coef, flips):
    paths = []
    err = 0.0
    maxgap = np.zeros(2)
    differences = np.zeros(2, int)
    tv = np.zeros(2)
    names = ("memory", "clipped", "small", "fixed")
    for tag, n in zip(names, (31, 31, 30, 40), strict=True):
        events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
        ar, logs = transfer(events, k % 2, flips)
        start = moments(Filter(ar, coef, "once", verify=False).prior())
        s = compress(start, n)
        entries = []
        if tag == "memory":
            archive = ar
            others = {
                j: compress(start, n0)
                for j, n0 in zip(names[1:], (31, 30, 40), strict=True)
            }
            trust = Trust(ar, coef, "memory", verify=False)
            locked = False
            ref = s.copy()
        for event in events:
            v = restore_total(s) if tag == "memory" else expand(s)
            pre = q.tools.prepare(event, x.law(k % 2), visible(v, False))
            masks = q.bits(event)
            probs = predict(v, masks, pre)
            idx = q.rank(probs.max(2).sum(1))
            if tag == "memory":
                clipped = others["clipped"]
                maxgap = np.maximum(
                    maxgap,
                    [
                        abs(v[3].sum() - s[30]),
                        abs(expand(clipped)[3].sum() - clipped[30]),
                    ],
                )
                p = invert(restore_total(ref))
                assert p.min() >= -1e-10
                alt = x.forecast(p, masks, pre[2], pre[4])
                err = max(err, float(abs(probs - alt.sum(0)).max()))
                assert idx == x.select(alt)
            row, known = q.tools.observe(event, pre, idx)
            mask = masks[idx]
            pack = q.v.packet(row, known, pre[2])
            y, z, _, _ = transition(v, row, mask, pack)
            s = compress(z, n)
            pred = {"memory": y}
            if tag == "memory":
                full = p * d.like(row, mask)
                full /= full.sum()
                pred["direct"] = read(full, mask, pack)
                ref = compress(
                    moments(
                        move(torch.from_numpy(full), torch.from_numpy(BASE)).numpy()
                    ),
                    31,
                )
                err = max(
                    err, float(abs(ref - s).max()), float(abs(y - pred["direct"]).max())
                )
                assert q.rank(y) == q.rank(pred["direct"]) and err < 1e-10
                for name, state in others.items():
                    ans, after, _, _ = transition(expand(state), row, mask, pack)
                    pred["shared_" + name] = ans
                    others[name] = compress(after, state.size)
                answers, _, locked = state_step(trust, row, mask, pack, locked)
                pred.update(
                    once=answers["once"],
                    discard=answers["discard"],
                    threshold=answers["memory"],
                    latch=answers["latch"],
                    smooth=answers["smooth"],
                )
                for j, ans in enumerate((y, pred["shared_clipped"])):
                    differences[j] += int(q.rank(ans) != q.rank(pred["shared_fixed"]))
                    tv[j] += abs(ans - pred["shared_fixed"]).sum() / 2
            entries.append((row, mask, pack, pred, (s.tobytes(), y.tobytes())))
        paths.append((logs, entries))
    main = paths[0][1]
    routes = {key: (0, key) for key in main[0][3]}
    routes.update({key: (i, "memory") for i, key in enumerate(names) if i})
    out, _ = score(paths, routes)
    clean = [(t, y ^ int(b), g) for (t, y, g), b in zip(archive, flips, strict=True)]
    before = [v[4] for v in main]
    good = replay(clean, coef, main, True)
    assert before == replay(archive, coef, main, False) and good == replay(
        clean, coef, main, True
    )
    revised = sum(
        q.rank(np.frombuffer(u[-1])) != q.rank(np.frombuffer(v[-1]))
        for u, v in zip(before, good, strict=True)
    )
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=classify(flips),
        error=max(err, trust.err),
        revised=revised,
        maxgap=maxgap.tolist(),
        differences=differences.tolist(),
        tv=tv.tolist(),
        trust=trust.path,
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
