"""A hidden offset correction acts on the intermediate timestamp of the chosen order."""

import json
from datetime import datetime, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

import numpy as np
import rtm_repair_memodaydory_amberhollowjay as m
from rtm_repair_memodaydory_amberhollowjay import a, r, v

SEEDS = range(250501001, 250501005)
ARMS = ("memory", "direct", "now", "average", "rare", "often", "erase", "opposite")
RATES = (0.04, 0.40)
PATHS = tuple((h, cut) for h in (0, 1) for cut in (*r.CUTS, 99))
P = np.array([13 if cut == 99 else 1 for _, cut in PATHS], float) / 52
TRANS = np.array([[RATES[h ^ int(t >= cut)] for h, cut in PATHS] for t in range(25)])


def make(rng, cell, year_range, zones, which):
    name = zones[int(rng.integers(len(zones)))]
    dates = a.windows(name, int(rng.integers(*year_range)))[1]
    day = dates[int(rng.integers(len(dates)))]
    final = which == 2
    flavor = int(rng.integers(3)) if final else which
    day += timedelta(days=int(flavor == 1))
    q = m.Call(
        cell,
        datetime(
            day.year,
            day.month,
            day.day,
            12 if flavor == 2 else 0,
            tzinfo=ZoneInfo(name),
        ),
        43200 if final else 21600,
    )
    if not final:
        first, second = m.pair(q)
        assert first != second
        assert pair(q, 1) == ((second, first) if which else (first, second))
    return q


def correction(q, order, middle):
    delta = int((middle.utcoffset() - q.local.utcoffset()).total_seconds())
    return -delta if order else delta


@lru_cache(maxsize=8192)
def pair(q, mode):
    out = []
    for order, base in enumerate(m.pair(q)):
        mid, _ = m.path(q, order)
        out.append(base + mode * correction(q, order, mid))
    return tuple(out)


class Clock:
    @staticmethod
    def run(q, key):
        order, mode = key
        mid, end = m.path(q, order)
        # Offset debt from the first stage is settled on the UTC axis at the end of the second.
        change = mid.utcoffset() - q.local.utcoffset()
        extra = (-change if order else change) if mode else timedelta(0)
        return int((a.unique(end) + extra).timestamp())

    @classmethod
    def observe(cls, bits, rng, years):
        calls = [make(rng, i, years, a.TRAIN, 0) for i in range(6)]
        return tuple(
            (q, cls.run(q, (int(t), 0))) for q, t in zip(calls, bits, strict=True)
        )


def release(seed, block, k):
    links = a.wiring(seed)[0]
    cut = r.split(seed, block, k)
    flag = k % 2
    rw, h, order, left, right, last, flip = [
        a.stream(seed, 20 + 8 * block + k, j) for j in range(7)
    ]
    mode = int(flip.integers(2))
    for i in range(24):
        start = k // 2 % 2
        if i and flip.random() < RATES[start ^ int(k >= 4 and i >= cut)]:
            mode ^= 1
        old, now = a.draw(rw, flag, links)
        history = Clock.observe(old, h, (2016, 2018))
        x, y, z, *other = order.permutation(6).tolist()
        scout = make(left, z, (2018, 2020), a.TRAIN, 0)
        options = tuple(make(right, j, (2018, 2020), a.TRAIN, 1) for j in other)
        final = tuple(make(last, j, (2020, 2026), a.TEST, 2) for j in (x, y))
        keys = [(int(t), mode) for t in now]
        yield (
            a.Board(flag, history, options, final),
            scout,
            v.Endpoint(Clock, None, keys, scout, options, final),
        )


def law(count):
    tab, p = v.c.sharpen(count)
    return np.array(p[10:], int) @ tab


def output_map(board):
    outputs = [
        tuple(pair(q, mode)[code >> (1 - j) & 1] for j, q in enumerate(board.final))
        for mode in (0, 1)
        for code in range(4)
    ]
    choices = sorted(set(outputs))
    return choices, np.eye(8)[[choices.index(x) for x in outputs]]


def request(prior, board, scout, service):
    old = m.recover(board.history)
    z = scout.cell
    x = int(m.decode(scout, service.first("same", True)) ^ old[z])
    mass = prior * (a.BITS[:, z] == x)
    # The second reading is the change bit XOR the unobserved correction.
    index = int(
        np.abs(
            mass.sum() - 2 * (mass @ a.BITS[:, [q.cell for q in board.options]])
        ).argmax()
    )
    q = board.options[index]
    y = int(m.decode(q, service.second("same", index)) ^ old[q.cell])
    label = sum(
        (a.BITS[:, t.cell] ^ old[t.cell]) << (1 - j) for j, t in enumerate(board.final)
    )
    counts = np.zeros((2, 4), int)
    np.add.at(counts, (a.BITS[:, q.cell] ^ y, label), mass)
    assert counts.sum() == mass.sum() and min(counts.sum(1)) > 0
    out, pool = output_map(board)
    return index, counts / counts.sum(), out, pool, (x, y)


def start():
    return np.column_stack((P, P)) / 2


def advance(state, ev, n):
    post = state * ev
    rate = TRANS[n + 1, None].T
    nxt = post * (1 - rate) + post[:, ::-1] * rate
    return nxt / nxt.sum()


def external(history):
    state = start()
    for n, ev in enumerate(history):
        rho = TRANS[n + 1]
        trans = np.stack((1 - rho, rho, rho, 1 - rho), 1).reshape(-1, 2, 2)
        state = np.einsum("hi,hij->hj", state * ev, trans)
    return state / state.sum()


def posterior(state, mat):
    weights = state.sum(0)[:, None] * mat
    return weights / weights.sum()


def choose(out, pool, p):
    scores = p.reshape(-1) @ pool
    return out[int(np.argmax(scores >= scores.max() - 1e-12))]


def audit(history, state, read):
    index = len(history) // 2
    old = history[index]
    base = state.copy(), read(state)
    copies = []
    for row in (old[::-1], old, old[::-1], old):
        history[index] = row
        f = start()
        for n, ev in enumerate(history):
            f = advance(f, ev, n)
        np.testing.assert_allclose(f, external(history), rtol=0, atol=1e-12)
        copies.append((f, read(f)))
    for left, right in ((base, copies[1]), (base, copies[3]), (copies[0], copies[2])):
        np.testing.assert_array_equal(left[0], right[0])
        assert left[1] == right[1]
    return int(copies[0][1] != base[1])


def validate(seed, k, counts):
    prior = law(counts[k % 2])
    history = []
    state = start()
    constant = {n: np.array([0.5, 0.5]) for n in ("average", "rare", "often")}
    pending = []
    for board, scout, s in release(seed, 4, k):
        i, mat, out, pool, _ = request(prior, board, scout, s)
        ev = mat.sum(1)
        ref = external(history)
        np.testing.assert_allclose(state, ref, rtol=0, atol=1e-12)

        def read(f, out=out, mat=mat, pool=pool):
            return choose(out, pool, posterior(f, mat))

        z = {
            "memory": read(state),
            "direct": read(ref),
            "now": choose(out, pool, mat),
            "erase": choose(out, pool, mat * np.array([[1], [0]])),
            "opposite": choose(out, pool, posterior(state[:, ::-1], mat)),
        }
        assert z["memory"] == z["direct"]
        for name, rate in zip(constant, (0.22, *RATES), strict=True):
            w = constant[name]
            z[name] = choose(out, pool, w[:, None] * mat)
            updated = w * ev
            constant[name] = (
                (1 - rate) * updated + rate * updated[::-1]
            ) / updated.sum()
        test = len(history) in (6, 12, 18)
        changed = audit(history, state, read) if test else 0
        diag = {
            "revision": int(test),
            "restored": changed,
            "ambiguous": int(len(out) < 8),
            "different": int(z["erase"] != z["memory"]),
        }
        state = advance(state, ev, len(history))
        history.append(ev)
        pending.append((s, z, {n: i for n in ARMS}, diag))
    return v.finish(pending, ARMS, r.split(seed, 4, k))


def batch(seed):
    counts = m.train(seed, Clock)
    return [validate(seed, k, counts) for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
