"""Do equal answer distributions preserve what the next decision needs?"""

import json

import numpy as np
import rtm_repair_memodaydory_springislewren as m
from rtm_repair_memodaydory_springislewren import (
    Endpoint,
    ReadOnly,
    a,
    clock,
    d,
    draw,
    g,
    own,
    q,
    query,
    x,
)

SEEDS = range(288101001, 288101009)


def edges(seed, k):
    return int(a.stream(seed, 118, k).integers(3, 14)), int(
        a.stream(seed, 119, k).integers(14, 23)
    )


def release(seed, k, pattern, interrupt, truth):
    block = 4
    turn, latest = edges(seed, k)
    first = a.stream(seed, 107, k).permutation(6)
    second = np.array([0, 1, 3, 2, 4, 5])[first]
    links = first
    cut = int(a.stream(seed, 120, k).integers(3, 23))
    gap = int(a.stream(seed, 121, k).integers(3, 15))
    rng = a.stream(seed, 71 + 2 * block, k)
    lag, orientation = int(rng.integers(3)), int(rng.integers(2))
    action = a.stream(seed, 72 + 2 * block, k)
    noon = a.stream(seed, 81 + block, k)
    rw, h, order, left, right, last, flip = [
        a.stream(seed, 20 + 8 * block + k, j) for j in range(7)
    ]
    mode = int(flip.integers(2))
    signs = []
    for n in range(24):
        if n == turn and pattern != "stable":
            links = second
        if n == latest and pattern in ("again", "return"):
            links = (
                first if pattern == "return" else np.array([0, 1, 4, 3, 2, 5])[first]
            )
        old, now = draw(rw, k % 2, links)
        past = clock.Clock.observe(old, h, (2016, 2018))
        x, y, w, b, c, _ = order.permutation(6).tolist()
        scout = clock.make(left, w, (2018, 2020), a.TRAIN, 0)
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
        if truth:
            group = np.empty(6, dtype=int)
            group[links] = np.repeat(np.arange(2), 3)
            for index in (0, 2):
                cell = options[index].cell
                flag = int(masked[index] and group[w] == group[cell])
                keys[cell] = (keys[cell][0], mode ^ flag)
        s = Endpoint(ReadOnly, None, keys, scout, options, final)
        yield a.Board(k % 2, past, options, final), scout, s, bits, masked
        selected = s.calls["same"][1][0]
        signs.append(bits[selected])
        if n + 1 == cut:
            orientation ^= 1
        assigned = orientation
        prob = 0.42 if n < lag else (0.12, 0.72)[assigned ^ signs[n - lag]]
        if flip.random() < (0.5 if interrupt and gap <= n + 1 < gap + 7 else prob):
            mode ^= 1


def empty(row, mask, pack):
    return x.decode(m.marginal(m.initial()), mask, row[3]).ravel() @ pack[2]


def trace(stream, flag, coef, tag, span=2):
    law = x.law(flag)
    steps = []
    for n, event in enumerate(stream):
        if n % span == 0:
            s = m.initial()
            signs = []
        gm = m.marginal(s)
        pre = q.tools.prepare(event, law, gm.sum(0))
        masks = q.bits(event)
        p = x.forecast(gm, masks, pre[2], pre[4])
        scores = p.sum(0).max(2).sum(1)
        assert np.array_equal(scores[:1], scores[1:2])
        gap = float(scores[2] - scores[0])
        pick = x.select(p)
        bits = event[3]
        i = bits[:2].index(bits[2]) if n % span == 0 and tag == "memory" else 2
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        obs, post = m.evidence(s, mask, row)
        ans = m.read(post, mask, pack)
        pred = {tag: ans}
        reset = empty(row, mask, pack)
        mirror = own.answer(p, i, row[7][1])
        assert abs(mirror - ans).max() < 1e-10 and q.rank(mirror) == q.rank(ans)
        if tag == "memory":
            pred.update(direct=mirror, reset=reset)
        signs.append(row[6])
        z, _ = m.transition(s, obs, d.match(signs), coef)
        assert abs(z - m.external(s, obs, d.match(signs), coef)).max() < 1e-10
        steps.append((row, pred, reset, z, pick, gap))
        s = z
    return steps


def compare(v, w):
    row, p, u, z, i, b = v
    other, r, h, y, j, c = w
    assert row[0] == other[0] and row[6] == other[6] and row[7][0] == other[7][0]
    ans = p["memory"]
    alt = r["other"]
    return {
        "d": float(abs(ans - alt).max()),
        "u": float(abs(u - h).max()),
        "state": float(abs(z - y).max()),
        "picked": [int(i), int(j)],
        "margin": [b, c],
        "change": int(q.rank(ans) != q.rank(alt)),
        "action": [int(row[2]), int(other[2])],
        "evidence": [int(row[7][1]), int(other[7][1])],
    }


def collision(cell):
    return max(cell["d"], cell["u"]) <= 1e-12 and cell["state"] > 1e-6


def bundle(seed, k, kind, interrupt, coef, span=2):
    paths = [
        trace(
            release(seed, k, kind, interrupt, x.truth(seed, k)), k % 2, coef, tag, span
        )
        for tag in ("memory", "other")
    ]
    logs = [[(v[0], v[1]) for v in vs] for vs in paths]
    rows = [compare(v, w) for v, w in zip(*paths, strict=True)]
    own.grade(logs)
    routes = {key: (i, key) for i, seq in enumerate(logs) for key in seq[0][1]}
    measured = [
        q.v.c.record(frames, routes, False, n)
        for n, frames in enumerate(zip(*logs, strict=True))
    ]
    for n, (part, record) in enumerate(zip(rows, measured, strict=True)):
        if n % span:
            assert (
                part["action"] == [2, 2]
                and part["evidence"][0] == part["evidence"][1]
                and part["u"] < 1e-12
            )
        else:
            assert part["action"][0] != 2
        part["hit"] = [int(all(record[0][key])) for key in ("memory", "other")]
    out = q.a.summary(measured, tuple(routes))
    out.update(kind=kind, interrupt=interrupt, steps=rows, span=span)
    return out


def batch(seed, idx, coef, span=2):
    return [
        bundle(seed, k, q.u.KINDS[(idx + k) % 4], (idx + k) % 8 >= 4, coef, span)
        for k in range(8)
    ]


def study(seeds):
    models = m.fit(seeds[0] + 50000)
    reports = [batch(s, i, models[1]) for i, s in enumerate(seeds)]
    return {
        "version": a.version(),
        "batches": reports,
        "fit": [t.tolist() for t in models],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
