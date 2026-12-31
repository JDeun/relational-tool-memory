"""Revalidate a learned transition rule after a hidden interruption."""

import json

import numpy as np
from rtm_repair_memodaydory_coralbeachtern import (
    OFF,
    Endpoint,
    ReadOnly,
    a,
    e,
    g,
    j,
    l,
    query,
    r,
    t,
    z,
)

SEEDS = range(266101001, 266101005)
ALPHA = 0.1


def window(seed, block, k):
    rng = a.stream(seed, 91 + block, k)
    return int(rng.integers(5, 10)), int(rng.integers(15, 20))


def release(seed, block, k, span=None):
    left_edge, right_edge = window(seed, block, k) if span is None else span
    links = a.wiring(seed)[0]
    cut = r.split(seed, block, k)
    rng = a.stream(seed, 71 + 2 * block, k)
    lag, orientation = int(rng.integers(3)), int(rng.integers(2))
    action = a.stream(seed, 72 + 2 * block, k)
    noon = a.stream(seed, 81 + block, k)
    rw, h, order, left, right, last, flip = [
        a.stream(seed, 20 + 8 * block + k, j) for j in range(7)
    ]
    mode = int(flip.integers(2))
    signs = []
    extra = a.stream(seed, 86 + block, k).random(24)
    for n in range(24):
        old, now = a.draw(rw, k % 2, links)
        past = z.Clock.observe(old, h, (2016, 2018))
        x, y, w, b, c, _ = order.permutation(6).tolist()
        scout = z.make(left, w, (2018, 2020), a.TRAIN, 0)
        p, q = action.integers(2, size=2).tolist()
        bits = (p, 1 - p, q)
        masked = (1, 1, 1 - (k // 2 % 2))
        options = tuple(
            g.option(right, cell, bit, u)
            for cell, bit, u in zip((b, b, c), bits, masked, strict=True)
        )
        style = int(noon.integers(2))
        final = tuple(query(last, j, style) for j in (x, y))
        keys = [(int(u), mode) for u in now]
        s = Endpoint(ReadOnly, None, keys, scout, options, final)
        yield a.Board(k % 2, past, options, final), scout, s, bits, masked
        selected = s.calls["same"][1][0]
        signs.append(bits[selected])
        if n + 1 == cut or (k >= 4 and n + 1 > cut and extra[n] < 0.4):
            orientation ^= 1
        assigned = orientation
        prob = 0.42 if n < lag else t.e.TRUE[assigned ^ signs[n - lag]]
        if flip.random() < (0.5 if left_edge <= n + 1 < right_edge else prob):
            mode ^= 1


def update(w, ratio):
    return w * ratio / (1 + w * (ratio - 1))


def readings(trace, prior, states, wide=False):
    weights = np.array([0.5, 0.5])
    cumulative = discount = cycle = 0.5
    out = []
    for n, ((row, ev), part) in enumerate(zip(trace, states, strict=True)):
        trained = l.mix(part, prior)
        if n % 6 == 0:
            cycle = 0.5

        def blend(q, x=trained):
            return q * x + (1 - q) * OFF

        pred = {
            "memory": blend(weights[0]),
            "trained": trained,
            "now": OFF,
            "half": blend(0.5),
            "cumulative": blend(cumulative),
            "discount": blend(discount),
            "cycle": blend(cycle),
            "unfit": l.mix(part, 0.0),
            "locked": l.soft(prior) @ part[0].sum((1, 2, 3)),
        }
        out.append((pred, weights[0]))
        mass = np.array([trained @ ev, OFF @ ev])
        ratio = mass[0] / mass[1]
        if wide:
            post = weights * mass
            weights = post / post.sum() @ np.array([[0.9, 0.1], [0.1, 0.9]])
        else:
            p = 0.1 + 0.8 * update(weights[0], ratio)
            weights = np.array([p, 1 - p])
        cumulative = update(cumulative, ratio)
        cycle = update(cycle, ratio)
        q = update(discount, ratio)
        discount = l.soft(0.8 * np.log([q, 1 - q]))[0]
    return out


def pending(trace, prior, extra=None):
    clean, fault = l.restore(trace)
    normal = readings(trace, prior, clean)
    broken = readings(trace, prior, fault)
    ref = readings(trace, prior, l.walk(trace, direct=True), True)
    records = []
    for n, ((row, ev), (pred, w), (direct, q), (bad, _)) in enumerate(
        zip(trace, normal, ref, broken, strict=True)
    ):
        assert (
            abs(w - q) < 1e-11
            and np.max(abs(pred["memory"] - direct["memory"])) < 1e-11
        )
        mat, pool = row[3], row[5]
        original = pred["memory"]
        pred["share"] = original
        diag = {"trust": round(1e9 * w), "revision": int(n in (6, 12, 18))}
        if extra is not None:
            pred, diag, external, damaged = extra(n, pred, diag)
        else:
            external, damaged = direct["memory"], bad["memory"]
        cur = pred["memory"]
        ids = {name: g.pick(mat, p, pool) for name, p in pred.items()}
        ids.update(
            direct=j.p.h.pooled(mat, pool, external),
            opposite=g.pick(mat, cur[::-1], pool),
            late=e.d.b.late(mat, pool, cur),
        )
        assert ids["memory"] == ids["direct"] and not row[1].done
        diag["restored"] = int(
            diag["revision"] and g.pick(mat, damaged, pool) != ids["memory"]
        )
        for key, p in pred.items():
            diag["log_" + key] = round(1e9 * np.log(p @ ev))
        records.append((row, ids, diag))
    return records


def score(seed, k, streams):
    arms = tuple(key for log in streams for key in log[0][1])
    assert len(set(arms)) == len(arms) and arms[0] == "memory"
    assert all(
        len(log) == 24 and all(not r[1].done for r, _, _ in log) for log in streams
    )
    rows = []
    for frames in zip(*streams, strict=True):
        hits, choice, answers, stats = {}, {}, {}, {}
        for row, ids, diag in frames:
            _, service, i, _, out, _, _, _ = row
            assert len(service.calls) == 1 and len(service.calls["same"]) == 2
            pred = {key: out[ix] for key, ix in ids.items()}
            result = service.grade({**pred, **dict(enumerate(out))})
            hits.update({key: result[key] for key in ids})
            choice.update(dict.fromkeys(ids, i))
            answers.update(pred)
            stats.update(diag)
        assert len({row[1].checked for row, _, _ in frames}) == 1
        assert all(row[0] == frames[0][0][0] for row, _, _ in frames)
        rows.append((hits, choice, answers, stats))
    lo, hi = window(seed, 4, k)

    def summary(items):
        return g.r.a.summary(items, arms)

    report = summary(rows)
    report.update(
        before=summary(rows[:lo]),
        gap=summary(rows[lo:hi]),
        back=summary(rows[hi:]),
        early=summary(rows[hi : hi + 4]),
    )
    return report


def batch(seed):
    counts, prior = l.train(seed)
    return [
        score(seed, k, [pending(l.sample(seed, 4, k, counts, release), prior)])
        for k in range(8)
    ]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
