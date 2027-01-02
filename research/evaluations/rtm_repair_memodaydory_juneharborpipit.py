"""Use randomized residuals to calibrate the value of an additional live probe."""

import json

import numpy as np
import rtm_repair_memodaydory_swiftelmchat as m
from rtm_repair_memodaydory_swiftelmchat import a, c, d, e, f, h, j, rank, u, v

SEEDS = range(274301001, 274301009)


def reader(first, weights, n=8):
    training = []
    for idx in range(n):
        seed = first + idx
        params = j.h.fit(seed)
        for k in range(8):
            kind = u.KINDS[(idx + k) % 4]
            logs, samples = m.history(
                seed, k, kind, (idx + k) % 8 >= 4, params, weights, True
            )
            dummy = [(None, p["memory"]) for _, p in logs]
            u.score(seed, k, kind, logs, dummy)
            training.extend(
                (*s, np.eye(4)[r[4].index(r[1].checked)])
                for s, (r, _) in zip(samples, logs, strict=True)
            )
    assert len(training) == 192 * n
    return h.train(training)


def signals(gm, flag, mask, z):
    return np.array(
        [1.0, flag, mask, gm.sum(0).min(), 1 - gm.sum(1).max(), z[0], z[1], z[1] - z[0]]
    )


def options(event, pre, gm, weights, model):
    board, scout, _, bits, mask = event
    _, x, tabs, out, pool, q = pre
    baseline = q[0].sum(0)[:4]
    assert np.max(abs(q[2].sum(0)[:4] - baseline)) < 1e-11
    values = np.zeros((3, 2))
    cache = {}
    for k, i in enumerate((0, 2)):
        for y in range(2):
            ev = tabs[:, i, y].sum(2)
            row = board, None, i, ev, out, pool, bits[i], (x, y)
            info = d.inputs(row, tabs, u.visible(row, scout, mask), weights)
            p = h.predict(e.posterior(gm, ev), info, model)
            prob = q[i, y].sum()
            assert np.max(abs(prob * p["analytic"] - q[i, y, :4])) < 1e-11
            assert abs(prob - (gm * ev).sum()) < 1e-11
            values[:, k] += prob * np.array(
                [p[n].max() for n in ("memory", "direct", "analytic")]
            )
            cache[i, y] = info, p
    assert np.max(abs(values[0] - values[1])) < 1e-11
    table = q.max(2).sum(1)
    assert np.max(abs(values[2] - table[[0, 2]])) < 1e-11
    features = np.stack([signals(gm, board.flag, mask[2], z) for z in values])
    return values, features, baseline, rank(table), cache


def residual(i, values, base, hits, first):
    k = int(i == 2)
    error = (hits - first) - (values[:, k] - base)
    return (3 if k else -1.5) * error


def data(seed, idx, weights, model):
    params = j.h.fit(seed)
    samples = []
    for k in range(8):
        kind = u.KINDS[(idx + k) % 4]
        laws, state, coef = j.prepare(params, k % 2)
        logs, before, signs = [], [], []
        rng = a.stream(seed, 100, k)
        for event in d.release(seed, k, kind, (idx + k) % 8 >= 4):
            gm = j.marginal(state)
            pre = m.prepare(event, laws, gm)
            vals, feat, base, _, cache = options(event, pre, gm, weights, model)
            i = int(rng.integers(3))
            row, known = m.observe(event, pre, i)
            info, p = cache[2 if i == 2 else 0, row[7][1]]
            assert np.array_equal(info[0], row[3])
            if i == 1:
                true = d.inputs(row, pre[2], known, weights)
                assert all(
                    np.array_equal(left, right)
                    for left, right in zip(info, true, strict=True)
                )
            logs.append(
                (
                    row,
                    {
                        "memory": p["memory"],
                        "direct": p["direct"],
                        "analytic": p["analytic"],
                    },
                )
            )
            before.append((vals, feat, base))
            signs.append(row[6])
            state = j.update(state, row[3], signs, coef)
        u.score(seed, k, kind, logs, [(None, p["memory"]) for _, p in logs])
        for (row, p), (vals, feat, base) in zip(logs, before, strict=True):
            target = row[4].index(row[1].checked)
            hits = np.array([int(rank(v) == target) for v in p.values()])
            first = int(rank(base) == target)
            samples.append((feat, residual(row[2], vals, base.max(), hits, first)))
    return samples


def regress(blocks):
    moments = []
    for samples in blocks:
        feat, y = map(np.stack, zip(*samples, strict=True))
        gram = np.einsum("nki,nkj->kij", feat, feat)
        rhs = np.einsum("nki,nk->ki", feat, y)
        moments.append((gram, rhs))
    result = []
    for skip in range(len(blocks)):
        train = [z for i, z in enumerate(moments) if i != skip or len(blocks) == 1]
        g, b = (np.sum(v, axis=0) for v in zip(*train, strict=True))
        result.append(
            np.stack(
                [
                    np.linalg.solve(l + 8 * np.eye(8), r)
                    for l, r in zip(g, b, strict=True)
                ]
            )
        )
    return np.stack(result)


def fit(first, weights, model, n=8):
    return regress([data(first + i, i, weights, model) for i in range(n)])


def pick(values, features, base, coeff):
    margins = values[:, 1] - values[:, 0] + np.einsum("aki,ki->ak", coeff, features)
    assert np.max(abs(margins[:, 0] - margins[:, 1])) < 1e-10
    flip = 1 if base == 0 else -1
    choices = np.where(np.min(flip * margins, axis=0) > 0.005, 2 - base, base)
    assert choices[0] == choices[1]
    return int(choices[0]), int(choices[2])


def live(seed, k, kind, interrupt, params, weights, model, coeff, neural):
    laws, start, coef = j.prepare(params, k % 2)
    state = other = start
    records, trace, ref, signs = [], [], [], []
    switches = 0
    for event in d.release(seed, k, kind, interrupt):
        gm = j.marginal(state)
        pre = m.prepare(event, laws, gm)
        vals, x, _, base, cache = options(event, pre, gm, weights, model)
        pair = pick(vals, x, base, coeff)
        i = pair[0 if neural else 1]
        switches += int(i != base)
        row, _ = m.observe(event, pre, i)
        info, p = cache[i, row[7][1]]
        assert rank(p["memory"]) == rank(p["direct"])
        if neural:
            preds = {
                "memory": p["memory"],
                "direct": p["direct"],
                "table_here": p["analytic"],
                "erased": p["erased"],
                "opposite": p["opposite"],
                "neural": p["neural"],
            }
        else:
            preds = {"adjusted": p["analytic"], "adjusted_read": p["memory"]}
        signs.append(row[6])
        state = j.update(state, row[3], signs, coef)
        other = j.update(other, row[3], signs, coef, "direct")
        assert abs(state - other).sum() < 2e-11
        records.append((row, preds))
        ref.append((state, p["memory"]))
        trace.append((info, row[6]))
    if not neural:
        return records, None, 0, switches
    bad = d.replay(trace, start, coef, model, h.predict, True)
    for flag in (False, True, False):
        check = d.replay(trace, start, coef, model, h.predict, flag)
        for (s, p), (st, pt) in zip(check, bad if flag else ref, strict=True):
            assert (
                s.tobytes() == st.tobytes()
                and p.tobytes() == pt.tobytes()
                and rank(p) == rank(pt)
            )
    return (
        records,
        bad,
        sum(rank(p) != rank(q) for (_, p), (_, q) in zip(ref, bad, strict=True)),
        switches,
    )


def trial(seed, k, kind, interrupt, params, weights, model, coeff):
    args = seed, k, kind, interrupt, params, weights, model
    main, bad, n, sw = live(*args, coeff, True)
    rival, _, _, rt = live(*args, coeff, False)
    table, _, _ = v.live(*args, False)
    simple, _, _ = v.live(*args, True)
    greedy = [
        (row, {"greedy": p["memory"], "greedy_table": p["table_here"]})
        for row, p in simple
    ]
    report = c.score(seed, k, kind, [main, table, rival, greedy], bad)
    report.update(interrupt=interrupt, damaged_answers=n, switches=sw, guarded=rt)
    return report


def batch(seed, idx, weights, model, coeff):
    params = j.h.fit(seed)
    return [
        trial(
            seed,
            k,
            u.KINDS[(idx + k) % 4],
            (idx + k) % 8 >= 4,
            params,
            weights,
            model,
            coeff,
        )
        for k in range(8)
    ]


def study(seeds):
    weights, _ = f.develop(seeds[0] + 30000, 4)
    before = f.snapshot(weights)
    model = reader(seeds[0] + 40000, weights)
    coeff = fit(seeds[0] + 50000, weights, model)
    coeff.flags.writeable = False
    reports = [batch(s, i, weights, model, coeff) for i, s in enumerate(seeds)]
    assert before == f.snapshot(weights)
    return {"version": a.version(), "batches": reports, "fit": list(coeff.shape)}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
