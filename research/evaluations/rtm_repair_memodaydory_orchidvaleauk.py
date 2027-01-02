"""Calibrate dependence strength on independent services before transfer."""

import json

import numpy as np
import rtm_repair_memodaydory_glenfieldswift as f
from rtm_repair_memodaydory_dewstonejay import (
    Endpoint,
    ReadOnly,
    draw,
    edges,
    g,
    m,
    query,
    r,
    rank,
    t,
    z,
)
from rtm_repair_memodaydory_glenfieldswift import a, e, j, u

SEEDS = range(272101001, 272101009)


def release(seed, k, pattern, interrupt):
    block = 4
    left_edge, right_edge = m.window(seed, block, k)
    if not interrupt:
        left_edge = 25
    turn, latest = edges(seed, k)
    first, second = a.wiring(seed)
    links = first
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
        if n == turn and pattern != "stable":
            links = second
        if n == latest and pattern in ("again", "return"):
            links = first if pattern == "return" else first[[0, 1, 4, 3, 2, 5]]
        old, now = draw(rw, k % 2, links)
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


def inputs(row, tabs, known, weights):
    i, y = row[2], row[7][1]
    assert np.all(row[3] > 0)
    table = (tabs[:, i, y] @ row[5][:4, :4]) / row[3][:, :, None]
    assert np.allclose(table.sum(2), 1)

    def model(**kw):
        return e.components(known, weights[0], True, **kw)[:, np.argsort(known[2])]

    return (
        row[3],
        known[0],
        table.reshape(20, 4),
        model(),
        model(outside=True),
        model(reverse=True),
    )


def views(post, info):
    _, obs, table, net, external, back = info
    product = j.factor(post)
    raw = np.array(
        [
            1.0,
            0.5 * abs(post - product).sum(),
            1 - post.sum(1).max(),
            post.sum(0).min(),
            obs[4],
            (1 + obs[1]) / 2,
        ]
    )
    x = raw / raw.sum()
    p, q = product.ravel(), post.ravel()
    t, n = p @ table, p @ net
    h, b = q @ table, q @ net
    return (x, n, b, t, h), (
        p @ external,
        q @ external,
        np.outer(np.full(10, 0.1), post.sum(0)).ravel() @ net,
        q @ back,
    )


def project(x, zero, one, target):
    # Box-constrained strictly convex Brier fit. Check projected stationarity.
    delta = one - zero
    d = x.shape[1]
    normal = (x.T * ((delta**2).sum(1))) @ x / len(x) + np.eye(d) * 1e-5
    rhs = x.T @ ((target - zero) * delta).sum(1) / len(x) + 0.5e-5
    theta = np.full(d, 0.5)
    for _ in range(5000):
        for i in range(d):
            theta[i] = np.clip(
                theta[i] + (rhs[i] - normal[i] @ theta) / normal[i, i], 0, 1
            )
        if abs(np.clip(theta + rhs - normal @ theta, 0, 1) - theta).max() < 1e-12:
            break
    assert abs(np.clip(theta + rhs - normal @ theta, 0, 1) - theta).max() < 1e-10
    return theta


def train(samples):
    x, n, b, t, h, y = map(np.stack, zip(*samples, strict=True))
    return tuple(
        project(x[:, 0:1] * 0 + 1 if const else x, left, right, y)
        for left, right in ((n, b), (t, h))
        for const in (False, True)
    )


def mix(weight, p, q):
    return p + weight * (q - p)


def predict(post, info, model):
    (x, n, b, t, h), (p, q, erase, rev) = views(post, info)
    w, s, v, c = model
    ans = mix(x @ w, n, b)
    explicit = (1 - sum(x * w)) * p + sum(x * w) * q
    return {
        "memory": ans,
        "direct": explicit,
        "analytic": h,
        "product": n,
        "neural": b,
        "constant": mix(s[0], n, b),
        "table_product": t,
        "table_fit": mix(x @ v, t, h),
        "table_constant": mix(c[0], t, h),
        "erased": erase,
        "opposite": rev,
    }


def replay(trace, state, coef, model, reader, broken):
    seq = []
    signs = []
    for idx, (info, sign) in enumerate(trace):
        post = e.posterior(j.marginal(state), info[0])
        p = reader(post, info, model)["memory"]
        signs.append(sign ^ int(broken and idx in (3, 9, 15)))
        state = j.update(state, info[0], signs, coef)
        seq.append((state, p))
    return seq


def trial(seed, k, kind, interrupt, params, weights, model, reader=predict):
    laws, start, coef = j.prepare(params, k % 2)
    state = other = start
    trace, ref, records, signs, features = [], [], [], [], []
    for event in release(seed, k, kind, interrupt):
        gm = j.marginal(state)
        row, tabs, q = j.transact(event, laws, gm, False)
        i, y = row[2], row[7][1]
        known = u.visible(row, event[1], event[4])
        info = inputs(row, tabs, known, weights)
        post = e.posterior(gm, row[3])
        sample, _ = views(post, info)
        assert (
            not q[..., 4:].any()
            and np.max(abs(q[i, y, :4] / q[i, y].sum() - sample[4])) < 1e-11
        )
        if model is None:
            features.append(sample)
            preds = {"memory": sample[2], "direct": sample[2], "analytic": sample[4]}
        else:
            preds = reader(post, info, model)
            assert rank(preds["memory"]) == rank(preds["direct"])
            assert np.max(abs(preds["memory"] - preds["direct"])) < 1e-10
            assert all(
                min(p) >= -1e-11 and abs(p.sum() - 1) < 1e-10 for p in preds.values()
            )
            alt = j.votes(tabs, row[5], j.marginal(other), True)
            assert i == rank(alt.max(2).sum(1)) and np.max(abs(q - alt)) < 1e-11
        signs.append(row[6])
        state = j.update(state, row[3], signs, coef)
        if model is not None:
            other = j.update(other, row[3], signs, coef, "direct")
            assert abs(state - other).sum() < 2e-11
        records.append((row, preds))
        ref.append((state, preds["memory"]))
        trace.append((info, row[6]))
    if model is None:
        u.score(seed, k, kind, records, ref)
        return [
            (*sample, np.eye(4)[row[4].index(row[1].checked)])
            for sample, (row, _) in zip(features, records, strict=True)
        ]
    bad = replay(trace, start, coef, model, reader, True)
    for flag in (False, True, False):
        check = replay(trace, start, coef, model, reader, flag)
        for (s, p), (st, pt) in zip(check, bad if flag else ref, strict=True):
            assert (
                s.tobytes() == st.tobytes()
                and p.tobytes() == pt.tobytes()
                and rank(p) == rank(pt)
            )
    summary = u.score(seed, k, kind, records, bad)
    summary["interrupt"] = interrupt
    summary["damaged_answers"] = sum(
        rank(p) != rank(q) for (_, p), (_, q) in zip(ref, bad, strict=True)
    )
    return summary


def batch(seed, idx, weights, model, reader=predict):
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
            reader,
        )
        for k in range(8)
    ]


def calibrate(first, weights, n=8):
    return [
        s
        for i in range(n)
        for history in batch(first + i, i, weights, None)
        for s in history
    ]


def study(seeds):
    weights, _ = f.develop(seeds[0] + 30000, 4)
    before = f.snapshot(weights)
    samples = calibrate(seeds[0] + 40000, weights)
    assert len(samples) == 1536
    model = train(samples)
    fitted = [x.tolist() for x in model]
    reports = [batch(s, i, weights, model) for i, s in enumerate(seeds)]
    assert before == f.snapshot(weights) and fitted == [x.tolist() for x in model]
    return {"version": a.version(), "batches": reports, "fit": fitted}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
