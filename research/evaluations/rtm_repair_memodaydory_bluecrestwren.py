"""Retain two partition correlations and balance the unretained mass."""

import json

import numpy as np
from rtm_repair_memodaydory_blueheathfinch import (
    a,
    classify,
    compress,
    damage,
    expand,
    h,
    invert,
    limits,
    m,
    q,
    score,
    transfer,
    transition,
    variant,
    visible,
    x,
)
from rtm_repair_memodaydory_pineheronchat import answer, init, prepare, votes

SEEDS = range(302501001, 302501009)
TAGS = ("memory", "mass", "random", "sum", "small")


def encode(v, tag, order):
    s = compress(v, 31)
    if tag in ("small", "sum"):
        return s, np.empty(0, np.uint8)
    k = (
        order
        if tag == "random"
        else np.argsort(
            -(v[0] if tag == "mass" else abs(v[3] - v[0] * s[30])), kind="stable"
        )[:2]
    )
    return np.r_[s, v[3, k]], np.array(k, dtype=np.uint8)


def decode(code, tag):
    s, idx = code
    if tag == "small":
        return expand(s)
    v = s[:30].reshape(3, 10)
    lo, hi = limits(v)
    lo[idx] = hi[idx] = s[31:]
    left, right = -1.0, 1.0
    assert lo.sum() - 1e-10 <= s[30] <= hi.sum() + 1e-10
    for _ in range(45):
        mid = (left + right) * 0.5
        c = np.clip(v[0] * mid, lo, hi)
        if abs(c.sum() - s[30]) < 1e-14:
            break
        if c.sum() < s[30]:
            left = mid
        else:
            right = mid
    z = np.vstack([v, c])
    assert abs(c.sum() - s[30]) < 1e-10 and invert(z).min() > -1e-10
    return z


def snap(code, y):
    return tuple(x.tobytes() for x in (*code, y))


def replay(ar, coef, certain, entries):
    code = encode(expand(init(ar, coef, 40, certain)), "memory", None)
    trace = []
    for row, mask, pack, _, _ in entries:
        y, z, _, _ = transition(decode(code, "memory"), row, mask, pack)
        code = encode(z, "memory", None)
        trace.append(snap(code, y))
    return trace


def run(seed, k, kind, interrupt, coef, flips):
    events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
    ar, logs = transfer(events, k % 2, flips)
    exact = expand(init(ar, coef, 40))
    rng = a.stream(seed, 140, k)

    def order():
        return rng.choice(10, 2, replace=False)

    codes = {
        tag: encode(exact, tag, order() if tag == "random" else None) for tag in TAGS
    }
    tv = np.zeros((len(TAGS), 4))
    error = 0.0
    entries = []
    for event in events:
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        p, _ = votes(exact, masks, pre)
        i = q.rank(p.max(2).sum(1))
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        ref, z, _, _ = transition(exact, row, mask, pack)
        pred = {"fixed": ref}
        for j, tag in enumerate(TAGS):
            v = decode(codes[tag], tag)
            y, nxt, _, _ = transition(v, row, mask, pack)
            pred[tag] = y
            if tag == "memory":
                u, _ = votes(v, masks, pre)
                direct = answer(u, row)
                pred["direct"] = direct
                error = max(error, float(abs(y - direct).max()))
                assert error < 1e-10 and q.rank(y) == q.rank(direct)
            codes[tag] = encode(nxt, tag, order() if tag == "random" else None)
            tv[j] += [
                abs(visible(v, mask) - visible(exact, mask)).sum() / 2,
                abs(y - ref).sum() / 2,
                int(q.rank(y) != q.rank(ref)),
                abs(v[3] - exact[3]).sum(),
            ]
        exact = z
        entries.append((row, mask, pack, pred, snap(codes["memory"], pred["memory"])))
    out, _ = score([(logs, entries)], {k: (0, k) for k in entries[0][3]})
    clean = [(u, y ^ int(f), b) for (u, y, b), f in zip(ar, flips, strict=True)]
    before = [e[4] for e in entries]
    good = replay(clean, coef, True, entries)
    assert before == replay(ar, coef, False, entries) and good == replay(
        clean, coef, True, entries
    )
    changes = sum(
        q.rank(np.frombuffer(u[2])) != q.rank(np.frombuffer(v[2]))
        for u, v in zip(before, good, strict=True)
    )
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=classify(flips),
        error=error,
        revised=changes,
        tv=tv.tolist(),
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
