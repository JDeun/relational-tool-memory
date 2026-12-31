"""Match the current public observations, contrasting earlier target identities."""

import json

import numpy as np
import rtm_repair_memodaydory_springislewren as m
from rtm_repair_memodaydory_springislewren import (
    Endpoint,
    ReadOnly,
    a,
    clock,
    draw,
    g,
    own,
    q,
    query,
    x,
)

SEEDS = range(288301001, 288301009)
from rtm_repair_memodaydory_moorlandauk import collision, compare, edges, trace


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
    placement = a.stream(seed, 122, k)
    for n in range(24):
        if n == turn and pattern != "stable":
            links = second
        if n == latest and pattern in ("again", "return"):
            links = (
                first if pattern == "return" else np.array([0, 1, 4, 3, 2, 5])[first]
            )
        old, now = draw(rw, k % 2, links)
        past = clock.Clock.observe(old, h, (2016, 2018))
        cells = order.permutation(6).tolist()
        if n % 3 == 0:
            b, c = placement.permutation([0, 1, 5]).tolist()[:2]
            swap = (b, c)
            x, y, w, _ = [v for v in cells if v not in swap]
        elif n % 3 == 1:
            x, y, w, c = [v for v in cells if v not in swap]
            b = swap[0]
        else:
            x, y, w, b, c, _ = cells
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


def align(left, right):
    index = np.arange(6)
    index[left], index[right] = right, left
    table = q.d.e.u.LINK
    perm = np.array(
        [
            int(np.flatnonzero((table == row).all((1, 2))).item())
            for row in table[:, index][:, :, index]
        ]
    )
    assert np.array_equal(perm[perm], np.arange(10))
    assert all(np.array_equal(perm[f], f[perm]) for f in m.GROUP)
    return perm


def certify(paths, rows, k):
    for n in range(0, 24, 3):
        r = paths[0][n][0]
        b, c = [r[0].options[i].cell for i in (0, 2)]
        perm = align(b, c)
        paired = k // 2 % 2 == 0 and len(set(rows[n]["evidence"])) == 1
        for j in (n, n + 1):
            z = paths[0][j][3]
            w = paths[1][j][3]
            diff = float(abs(z[:, :, perm, :] - w).max())
            rows[j].update(aligned=diff, symmetry=paired)
            if paired:
                assert diff < 1e-12 and rows[j]["d"] < 1e-12 and rows[j]["u"] < 1e-12
        if paired:
            assert collision(rows[n + 1])


def bundle(seed, k, kind, interrupt, coef, span=3):
    paths = [
        trace(
            release(seed, k, kind, interrupt, x.truth(seed, k)), k % 2, coef, tag, span
        )
        for tag in ("memory", "other")
    ]
    logs = [[(v[0], v[1]) for v in vs] for vs in paths]
    rows = [compare(v, w) for v, w in zip(*paths, strict=True)]
    certify(paths, rows, k)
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


def batch(seed, idx, coef, span=3):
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
