"""Use three public calendar conditions to vary the form of mode overlap."""

import json

import numpy as np
import rtm_repair_memodaydory_heathduneauk as h
from rtm_repair_memodaydory_elmcrestjay import a, f, g, r, t, v, z
from rtm_repair_memodaydory_heathduneauk import e, u, w

SEEDS = range(262301001, 262301005)
GROUPS = ("fixed", "swap", "partial")
ARMS = (*h.ARMS, *(k + j for k in GROUPS for j in ("exp", "now")))


def kind(q):
    left, right = (z.pair(q, i) for i in (0, 1))
    if left == right and left[0] != left[1]:
        return 0
    if left == right[::-1] and left[0] != left[1]:
        return 1
    if set(left) != set(right) and set(left) & set(right):
        return 2
    return -1


def query(rng, j, style):
    for _ in range(256):
        q = f.query(rng, j, False)
        if kind(q) == style:
            return q
    raise ValueError("calendar form unavailable")


def release(seed, block, k):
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
        style = int(noon.integers(3))
        final = tuple(query(last, j, style) for j in (x, y))
        keys = [(int(u), mode) for u in now]
        s = v.Endpoint(z.Clock, None, keys, scout, options, final)
        yield a.Board(k % 2, past, options, final), scout, s, bits, masked
        selected = s.calls["same"][1][0]
        signs.append(bits[selected])
        if n + 1 == cut or (k >= 4 and n + 1 > cut and extra[n] < 0.4):
            orientation ^= 1
        assigned = orientation
        prob = 0.42 if n < lag else t.e.TRUE[assigned ^ signs[n - lag]]
        if flip.random() < prob:
            mode ^= 1


def sample(seed, block, k, counts):
    prior = z.law(counts[k % 2])
    return [
        g.pull(prior, event, lambda *_, n=n: (n + block) % 3)
        for n, event in enumerate(release(seed, block, k))
    ]


def collect(seed, block, k, counts, curves, choose):
    state = u.start()
    signs = []
    rows = []
    notes = []
    for event in release(seed, block, k):
        board, _, _, _, mask = event
        curve = curves[board.flag, 1 - mask[2]]

        def select(tabs, bits, pool, st=state, cv=curve):
            i, note = choose(st, signs, cv, tabs, bits, pool)
            notes.append(note)
            return i

        row = g.pull(z.law(counts[board.flag]), event, select)
        signs.append(row[6])
        if len(signs) < 24:
            state = u.step(state, row[3].sum(1), signs)
        rows.append(row)
    assert len(rows) == len(notes) == 24
    return rows, notes


def fit(seed):
    counts = u.m.train(seed, z.Clock)
    train = [sample(seed, b, k, counts) for b in range(4) for k in range(8)]
    return (
        counts,
        {k: w.pack_table(p) for k, p in e.prepare(train, counts).items()},
        e.d.c.calibrate(train),
    )


def groups(log):
    for row, ids, diag in log:
        i, j = map(kind, row[0].final)
        assert i == j and 0 <= i < 3
        assert (diag["distinct"] == 0) == (i < 2)
        for n, k in enumerate(GROUPS):
            diag[k] = int(n == i)
            ids[k + "exp"] = ids["full_exp" if n == i else "memory"]
            ids[k + "now"] = ids["now" if n == i else "memory"]


def compare(seed, k, counts, tables, widths):
    logs = [
        collect(seed, 4, k, counts, tables, lambda *args, t=t: w.choose(*args, t))
        for t in ("memory", "full")
    ]
    x, y = e.h.sessions(logs, widths, ())
    for (row, _, _), (other, _, _) in zip(x, y, strict=True):
        assert row[2] == other[2] and np.array_equal(row[7], other[7])
    h.annotate(x, logs[0][0], widths)
    groups(x)
    return g.compare([x, y], ARMS, "analytic", seed, k)


def batch(seed):
    params = fit(seed)
    return [compare(seed, k, *params) for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
