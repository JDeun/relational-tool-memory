"""Compare a common first switch against subsequent stochastic reversals."""

import json

import numpy as np
import rtm_repair_memodaydory_riverbeechjay as g
from rtm_repair_memodaydory_riverbeechjay import a, f, m, r, t, v, z

SEEDS = range(256101001, 256101005)
ARMS = ("memory", "direct", "single", "repeat", "blend", "now")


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
        restricted = bool(noon.integers(2))
        final = tuple(f.query(last, j, restricted) for j in (x, y))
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


def start():
    state = np.zeros((3, 3, 2, 2))
    state[0] = 1 / 12
    return state


def mode(state):
    return state.sum((0, 1, 2))


def types(state):
    prior = state[0] * 0.5 + state[1:]
    joint = prior.sum((1, 2))
    w = joint.sum(1)
    return w, joint / w[:, None]


def rates(signs):
    n = len(signs) - 1
    return np.array(
        [
            t.e.TRUE[[signs[n - i], 1 - signs[n - i]]] if n >= i else [0.42, 0.42]
            for i in range(3)
        ]
    )[:, :, None]


def hazard(length):
    return 1 / (19 - length) if length in r.CUTS else 0.0


def step(state, ev, signs):
    post = state * ev
    u, left, right = post / post.sum()
    move = hazard(len(signs)) * u
    incoming = 0.5 * move[:, ::-1]
    phase = np.stack(
        (u - move, left + incoming, 0.6 * right + 0.4 * right[:, ::-1] + incoming)
    )
    flip = rates(signs)
    return phase * (1 - flip) + phase[..., ::-1] * flip


def expanded():
    return np.full((2, 13, 3, 2, 2), 1 / 312)


def external(state, ev, signs):
    n = len(signs)
    prob = np.zeros((2, 13))
    cuts = np.arange(6, 19)
    prob[:, cuts == n] = 1
    prob[1, cuts < n] = 0.4
    switch = prob[:, :, None, None, None]
    post = state * ev
    moved = post * (1 - switch) + post[:, :, :, ::-1, :] * switch
    flip = np.full((3, 2), 0.42)
    for lag in range(min(n, 3)):
        flip[lag] = t.e.TRUE[np.arange(2) ^ signs[-1 - lag]]
    matrix = np.stack((1 - flip, flip, flip, 1 - flip), -1).reshape(3, 2, 2, 2)
    return np.einsum("btlom,lomj->btloj", moved, matrix) / post.sum()


def compress(full, n):
    end = max(0, min(13, n - 5))
    return np.stack(
        (full[:, end:].sum((0, 1)), full[0, :end].sum(0), full[1, :end].sum(0))
    )


def replay(stream, broken=False, record=False):
    state = start()
    signs = []
    rows = []
    for n, (_, _, _, mat, _, pool, bit, _) in enumerate(stream):
        p = mode(state)
        j = g.pick(mat, p, pool)
        rows.append((j, state.copy() if record else None))
        signs.append(bit ^ int(broken and n in (3, 9, 15)))
        state = step(state, mat.sum(1), signs)
    return rows, state


def restore(stream):
    clean = replay(stream, record=True)
    fault = None
    for flag in (True, False, True, False):
        rerun = replay(stream, flag, True)
        if flag and fault is None:
            fault = rerun
        ref = fault if flag else clean
        assert ref[1].tobytes() == rerun[1].tobytes()
        for (i, x), (j, y) in zip(ref[0], rerun[0], strict=True):
            assert i == j and x.tobytes() == y.tobytes()
    return clean[0], fault[0]


def grade_type(prob, recurring):
    return {
        "brier": round((prob - recurring) ** 2 * 1e9),
        "right": int((prob - 0.5) * (2 * recurring - 1) > 1e-12),
        "tie": int(abs(prob - 0.5) <= 1e-12),
        "confident": int(abs(prob - 0.5) > 0.25),
        "distance": round(abs(prob - 0.5) * 1e9),
    }


def validate(seed, k, counts):
    stream = sample(seed, 4, k, counts)
    clean, broken = restore(stream)
    full = expanded()
    signs = []
    pending = []
    for n, row in enumerate(stream):
        _, s, i, mat, out, pool, bit, _ = row
        j, state = clean[n]
        np.testing.assert_allclose(compress(full, n), state, atol=1e-12, rtol=0)
        weights, conditional = types(state)
        if n <= 7:
            assert abs(weights[1] - 0.5) < 1e-12
        if n >= 18:
            assert state[0].sum() == 0
        ref = full.sum((0, 1, 2, 3))
        ids = {
            "memory": j,
            "direct": g.pick(mat, ref, pool),
            "single": g.pick(mat, conditional[0], pool),
            "repeat": g.pick(mat, conditional[1], pool),
            "blend": g.pick(mat, conditional.mean(0), pool),
            "now": f.rank(mat.ravel() @ pool),
        }
        assert ids["direct"] == j
        ev = mat.sum(1)
        post = state * ev
        prob = types(post / post.sum())[0][1]
        if n <= 6:
            assert abs(prob - 0.5) < 1e-12
        test = n in (6, 12, 18)
        diag = {
            "revision": int(test),
            "restored": int(test and broken[n][0] != j),
            "different": int(ids["single"] != ids["repeat"]),
            "separated": int(abs(prob - 0.5) > 1e-12),
        }
        pending.append(
            (
                s,
                {tag: out[id0] for tag, id0 in ids.items()},
                {tag: i for tag in ids},
                diag,
            )
        )
        signs.append(bit)
        full = external(full, ev, signs)
    assert all(not s.done for s, *_ in pending)
    pending[-1][-1].update(grade_type(prob, int(k >= 4)))
    for row in pending[:-1]:
        row[-1].update(dict.fromkeys(pending[-1][-1].keys() - row[-1].keys(), 0))
    return v.finish(pending, ARMS, r.split(seed, 4, k))


def batch(seed):
    counts = m.train(seed, z.Clock)
    return [validate(seed, k, counts) for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
