"""Choose the sign of an otherwise equivalent intervention from past delay evidence."""

import json

import numpy as np
from rtm_repair_memodaydory_orchardrockkite import (
    Enumerate,
    Memory,
    a,
    classify,
    damage,
    h,
    initial,
    m,
    moments,
    prepare,
    q,
    replay,
    score,
    train,
    transfer,
    variant,
    votes,
    x,
)

SEEDS = range(304901001, 304901009)


def choose(w, scale, last, bits, probs, dup, mode):
    i = q.rank(probs.max(2).sum(1))
    if not dup or i != 0 or mode == 0:
        return i
    assert np.array_equal(probs[0], probs[1]) and bits[0] != bits[1]
    score = []
    for bit in bits[:2]:
        z = np.array([2 * int(bit) - 1, last[-1], last[-2]])
        score.append(abs(0.16 + scale * (w @ np.r_[z, -z])))
    return q.rank(mode * np.array(score))


def collect(seed, k, kind, interrupt, coef, flips, models, mode):
    events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
    ar, logs = transfer(events, k % 2, flips)
    start = initial(ar, coef)
    bank = {
        t: Memory(start, ar, models, t) for t in ("memory", "local", "fixed", "readout")
    }
    ref = Enumerate(start, ar, models)
    b = bank["memory"]
    entries = []
    error = 0.0
    choices = 0
    for event in events:
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        p, dup = votes(b.prior(), masks, pre)
        bits = event[3]
        i = choose(b.b, b.scale, b.last, bits, p, dup, mode)
        alt, other = votes(moments(ref.prior()), masks, pre)
        assert i == choose(ref.w, ref.scale, ref.signs, bits, alt, other, mode)
        choices += int(dup and i < 2)
        assert abs(p.max(2).sum(1)[i] - p.max(2).sum(1).max()) < 1e-10
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        pred = {tag: g.see(row, mask, pack) for tag, g in bank.items()}
        direct = ref.see(row, mask, pack)
        y = pred["memory"]
        error = max(
            error,
            float(abs(direct - y).max()),
            float(abs(b.prior() - moments(ref.prior())).max()),
            float(abs(b.b - ref.w).max()),
        )
        assert q.rank(y) == q.rank(direct) and error < 1e-10
        pred["direct"] = direct
        entries.append((row, mask, pack, pred, b.snap(y)))

    return ar, logs, entries, error, choices


def run(seed, k, kind, interrupt, coef, flips, models):
    paths = [
        collect(seed, k, kind, interrupt, coef, flips, models, j) for j in (1, -1, 0)
    ]
    routes = {key: (0, key) for key in paths[0][2][0][3]}
    diffs = []
    for j, tag in enumerate(("minimum", "first"), 1):
        for name in ("memory", "local", "fixed", "readout"):
            routes[tag if name == "memory" else tag + "_" + name] = (j, name)
        at = 20
        for t, (u, v) in enumerate(zip(paths[0][2], paths[j][2], strict=True)):
            if u[0][2] != v[0][2]:
                assert {u[0][2], v[0][2]} == {0, 1}
                at = t
                break
            assert u[4] == v[4]
        diffs.append(at)
    out, _ = score([(v[1], v[2]) for v in paths], routes)
    ar, _, entries, _error, choices = paths[0]
    clean = [(u, y ^ int(f), b) for (u, y, b), f in zip(ar, flips, strict=True)]
    before = [e[4] for e in entries]
    good = replay(clean, coef, models, True, entries)
    assert before == replay(ar, coef, models, False, entries) and good == replay(
        clean, coef, models, True, entries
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
        error=max(r[3] for r in paths),
        choices=choices,
        diverge=diffs,
        revised=changes,
        lagged=True,
    )
    return out


def study(seeds):
    first = seeds[0]
    fit = m.fit(first + 50000)
    models, curves = train(first + 60000, fit[1])
    batches = [
        [
            run(
                first + i,
                k,
                q.u.KINDS[(i + k) % 4],
                (i + k) % 8 >= 4,
                fit[1],
                damage(first + i, k, variant(first, k, i)),
                models,
            )
            for k in range(8)
        ]
        for i in range(8)
    ]
    return {
        "version": a.version(),
        "batches": batches,
        "fit": [v.tolist() for v in fit],
        "curves": curves,
        "weights": {k: w.tolist() for k, w in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
