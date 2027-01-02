"""Keep the two observable marginals and one shared interpretation moment."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_ashmerepipit import (
    BASE,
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
    move,
    q,
    read,
    score,
    train,
    transfer,
    variant,
    x,
)

SEEDS = range(300701001, 300701009)
GROUP = np.argsort(m.GROUP[:3], axis=1)


def moments(p):
    u, v = p[:, :, 0] + p[:, :, 1]
    l, r = p[:, :, 0] - p[:, :, 1]
    return np.stack([u + v, l + r, l - r, u - v])


def invert(v):
    a, b, d, c = v
    return (
        np.stack(
            [
                np.stack([a + b + d + c, a - b - d + c], -1),
                np.stack([a + b - d - c, a - b + d - c], -1),
            ]
        )
        / 4
    )


def limits(v):
    a, b, d = v[:3]
    return -a + abs(b + d), a - abs(b - d)


def compress(v, n):
    if n == 40:
        return v.ravel().copy()
    if n == 31:
        return np.r_[v[:3].ravel(), v[3].sum()]
    assert n == 30
    return v[:3].ravel().copy()


def expand(s):
    if s.size == 40:
        return s.reshape(4, 10)
    a, b, d = v = s[:30].reshape(3, 10)
    c = a * s[30] if s.size == 31 else b * d / np.maximum(a, 1e-300)
    return np.vstack([v, np.clip(c, *limits(v))])


def visible(v, mask):
    a, b, d = v[:3]
    w = np.where(mask, d, b)
    return np.stack([a + w, a - w], -1) / 2


def predict(v, masks, pre):
    return np.stack(
        [
            q.j.votes(pre[2][:, i : i + 1], pre[4], visible(v, mask))[0, :, :4]
            for i, mask in enumerate(masks)
        ]
    )


def transition(v, row, mask, pack, rho=0.16):
    a, b, d, c = v
    e, f = row[3].T
    alpha, beta = (e + f) / 2, (e - f) / 2
    w = np.where(mask, d, b)
    mass = alpha * a + beta * w
    norm = mass.sum()
    post = (
        np.stack(
            [
                mass,
                alpha * b + beta * np.where(mask, c, a),
                alpha * d + beta * np.where(mask, a, c),
                alpha * c + beta * np.where(mask, b, d),
            ]
        )
        / norm
    )
    y = visible(post, mask).ravel() @ pack[2]
    z = 0.9 * post + 0.05 * (post[:, GROUP[1]] + post[:, GROUP[2]])
    z[1:3] *= rho
    return y, z, beta, norm


def bound(v):
    z = expand(compress(v, 31))
    lo, hi = limits(v)
    return z, np.maximum(abs(lo - z[3]), abs(hi - z[3]))


def cert(pre, masks, p, alt, eps):
    a = p.max(2).sum(1)
    b = alt.max(2).sum(1)
    assert abs(a - b).max() <= eps + 1e-10
    subset = (
        [0, 2]
        if np.array_equal(pre[2][:, 0], pre[2][:, 1])
        and np.array_equal(masks[0], masks[1])
        else [0, 1, 2]
    )
    gap = np.diff(np.sort(a[subset])[-2:]).item()
    guaranteed = gap > 2 * eps + 1e-10
    same = q.rank(a) == q.rank(b)
    assert not guaranteed or same
    return np.array([1, int(guaranteed), int(same)])


def replay(ar, coef, entries, certain):
    s = compress(moments(Filter(ar, coef, "once", certain, False).prior()), 31)
    trace = []
    for row, mask, pack, _, _ in entries:
        y, z, _, _ = transition(expand(s), row, mask, pack)
        s = compress(z, 31)
        trace.append((s.tobytes(), y.tobytes()))
    return trace


def run(seed, k, kind, interrupt, coef, flips, models, compact):
    paths = []
    error = 0.0
    checks = np.zeros(3, int)
    largest = 0.0
    one, eps = None, None
    for n in (31, 30, 40):
        events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
        ar, logs = transfer(events, k % 2, flips)
        fixed = Fixed(ar, coef)
        s = compress(moments(fixed.p), n)
        entries = []
        if n == 31:
            net = Packed(ar, coef, models, compact)
            ext = Gate(ar, coef, models, "local")
            small = compress(moments(fixed.p), 30)
            ref = s.copy()
        for t, event in enumerate(events):
            v = expand(s)
            pre = q.tools.prepare(event, x.law(k % 2), visible(v, False))
            masks = q.bits(event)
            p = predict(v, masks, pre)
            i = q.rank(p.max(2).sum(1))
            if n != 30:
                full = fixed.p if n == 40 else invert(expand(ref))
                alt = x.forecast(full, masks, pre[2], pre[4])
                error = max(error, float(np.max(abs(p - alt.sum(0)))))
                assert i == x.select(alt)
            if n == 31 and t:
                assert one is not None and eps is not None
                checks += cert(
                    pre,
                    masks,
                    predict(moments(fixed.p), masks, pre),
                    predict(one, masks, pre),
                    eps,
                )
            row, known = q.tools.observe(event, pre, i)
            mask = masks[i]
            pack = q.v.packet(row, known, pre[2])
            y, z, _, _ = transition(v, row, mask, pack)
            s = compress(z, n)
            pred = {"memory": y}
            if n == 31:
                post = full * d.like(row, mask)
                post /= post.sum()
                pred["direct"] = read(post, mask, pack)
                ref = compress(
                    moments(
                        move(torch.from_numpy(post), torch.from_numpy(BASE)).numpy()
                    ),
                    31,
                )
                error = max(
                    error,
                    float(abs(s - ref).max()),
                    float(abs(y - pred["direct"]).max()),
                )
                part, radius = bound(moments(fixed.p))
                _, one, beta, norm = transition(part, row, mask, pack)
                eps = 0.16 * (abs(beta) @ radius) / (2 * norm)
                pred["shared_fixed"] = fixed.step(row, mask, pack)
                truth = moments(fixed.p)
                diff = np.max(abs(truth[1:3] - one[1:3]), 0).sum() / 2
                assert diff <= eps + 1e-10
                largest = max(largest, float(diff))
                pred["shared_small"], other, _, _ = transition(
                    expand(small), row, mask, pack
                )
                small = compress(other, 30)
                pred["neural"] = net.predict(row, mask, pack)[0]["memory"]
                pred["local"] = ext.predict(row, mask, pack)[0]["local"]
                error = max(error, net.err)
            if n == 40:
                val = fixed.step(row, mask, pack)
                error = max(
                    error,
                    float(abs(y - val).max()),
                    float(abs(s - moments(fixed.p).ravel()).max()),
                )
                assert q.rank(y) == q.rank(val)
            assert error < 1e-10
            entries.append((row, mask, pack, pred, (s.tobytes(), y.tobytes())))
        paths.append((logs, entries))
        if n == 31:
            archive = ar
    main = paths[0][1]
    routes = {key: (0, key) for key in main[0][3]}
    routes.update(small=(1, "memory"), fixed=(2, "memory"))
    out, _ = score(paths, routes)
    clean = [(u, y ^ int(f), b) for (u, y, b), f in zip(archive, flips, strict=True)]
    before = [v[4] for v in main]
    good = replay(clean, coef, main, True)
    assert before == replay(archive, coef, main, False) and good == replay(
        clean, coef, main, True
    )
    revised = sum(
        q.rank(np.frombuffer(l[1])) != q.rank(np.frombuffer(r[1]))
        for l, r in zip(before, good, strict=True)
    )
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=classify(flips),
        error=error,
        revised=revised,
        checks=checks.tolist(),
        largest=largest,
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
