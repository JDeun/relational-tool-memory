"""Pair two reachable tool histories before testing a hidden-state intervention."""

import json

import numpy as np
from rtm_repair_memodaydory_ashmerepipit import (
    Filter,
    Fixed,
    Gate,
    Packed,
    a,
    classify,
    d,
    damage,
    fold,
    h,
    m,
    q,
    read,
    score,
    train,
    variant,
    verify,
    x,
)

SEEDS = range(300501001, 300501009)
KEYS = ("memory", "swap", "zero", "local", "fixed", "once")


def collect(seed, k, kind, interrupt, coef, flips, models, compact, idx):
    events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
    archive, logs = [], []
    for flag in flips:
        e = next(events)
        pre = q.tools.prepare(e, x.law(k % 2), m.marginal(m.initial()).sum(0))
        row, _ = q.tools.observe(e, pre, idx)
        mask = q.bits(e)[idx]
        tabs = []
        for y in range(2):
            ev = pre[2][:, idx, y].sum(2)
            tabs.append(m.expand(np.stack([ev, q.swap(ev, mask)])))
        assert abs(sum(tabs) - 1).max() < 1e-10
        archive.append((np.stack(tabs), int(row[7][1]) ^ int(flag), row[6]))
        logs.append((row, {}))
    p = Packed(archive, coef, models, compact)
    f = Fixed(archive, coef)
    bank = Filter(archive, coef, "once", verify=False)
    other = [Gate(archive, coef, models, tag) for tag in ("zero", "local")]
    start = p.prior.copy()
    hidden = p.state.clone()
    entries = []
    for event in events:
        pre = q.tools.prepare(event, x.law(k % 2), f.p.sum(0))
        masks = q.bits(event)
        v = x.forecast(f.p, masks, pre[2], pre[4])
        i = x.select(v)
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        pred, snap = p.predict(row, mask, pack)
        y = f.step(row, mask, pack)
        pred["fixed"] = y
        pred["once"] = read(bank.advance([d.like(row, mask)], row[6]), mask, pack)
        for b in other:
            pred.update(b.predict(row, mask, pack)[0])
        entries.append((row, mask, pack, pred, (snap, f.p.tobytes(), y.tobytes())))
    return archive, logs, entries, p.err, start, hidden


def features(branch):
    archive, _, entries, _, start, _ = branch
    row, mask, pack = entries[0][:3]
    return (
        tuple((t.tobytes(), int(y)) for t, y, b in archive),
        start.tobytes(),
        row[2],
        row[6],
        row[7],
        d.like(row, mask).tobytes(),
        mask.tobytes(),
        pack[2].tobytes(),
    )


def same_prior(p, ref):
    assert p.size == ref.size == 40
    return np.max(abs(p.ravel() - ref.ravel())) < 1e-10


def run(seed, k, kind, interrupt, coef, flips, models, compact):
    left, right = pair = [
        collect(seed, k, kind, interrupt, coef, flips, models, compact, j)
        for j in (0, 1)
    ]
    assert all(t[2] != v[2] for t, v in zip(left[0], right[0], strict=True))
    exact = features(left) == features(right)
    eligible = exact and not np.array_equal(left[5].numpy(), right[5].numpy())

    def after(w):
        return np.frombuffer(w[2][0][4][0][1])

    changed = eligible and bool(abs(after(left) - after(right)).max() > 1e-10)
    if exact:
        assert np.array_equal(left[2][0][3]["memory"], right[2][0][3]["memory"])
    for z, w in (pair, pair[::-1]):
        reader = Gate(z[0], coef, models, "swap")
        if eligible:
            reader.state = w[5].clone()
        for i, v in enumerate(z[2]):
            pred = v[3]
            pred["swap"] = (
                reader.predict(*v[:3])[0]["swap"] if eligible else pred["memory"]
            )
            if eligible and i == 0:
                assert np.max(abs(pred["swap"] - pred["memory"])) < 1e-10
                assert same_prior(reader.prior, after(w))
    routes = {key: (0, key) for key in left[2][0][3]}
    routes.update({"other_" + key: (1, key) for key in KEYS})
    out, rows = score([(w[1], w[2]) for w in pair], routes)
    revised = [verify(w[0], coef, flips, models, compact, w[2]) for w in pair]
    matched = []
    for frames in (rows[1:2], rows[1:]):
        hits = []
        for key in KEYS:
            hits.append(
                sum(
                    int(all(r[0][prefix + key]))
                    for r in frames
                    for prefix in ("", "other_")
                )
            )
        altered = sum(
            int(r[2][p + "memory"] != r[2][p + "swap"])
            for r in frames
            for p in ("", "other_")
        )
        matched.append([len(frames) * 2, *hits, altered] if eligible else [0] * 8)
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=classify(flips),
        error=max(left[3], right[3]),
        revised=revised[0],
        second=revised[1],
        exact=exact,
        eligible=eligible,
        changed=changed,
        matched=matched,
    )
    return out


def study(seeds):
    first = seeds[0]
    fit = m.fit(first + 50000)
    models, curves = train(first + 60000, fit[1])
    compact = fold(models["memory"])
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
                compact,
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
        "weights": {k: [z.tolist() for z in w] for k, w in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
