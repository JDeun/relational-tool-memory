"""Track the latent delay between a selected intervention and a later internal update."""

import json

import numpy as np
import rtm_repair_memodaydory_granitecovechat as e
from rtm_repair_memodaydory_granitecovechat import a, m, r, v, z

SEEDS = range(252101001, 252101005)
ARMS = ("memory", "direct", "immediate", "scrambled", "reverse", "blind", "now")


def direction(signs, coin, active):
    if len(signs) < 2 or not active:
        return int(coin)

    def score(s):
        x = 2 * np.asarray([*signs, s]) - 1
        # Penalize both strong positive and strong negative correlations across lags.
        return sum((x[:-j] @ x[j:]) ** 2 for j in (1, 2))

    p, q = score(0), score(1)
    return int(coin) if p == q else int(q < p)


def release(seed, block, k):
    links = a.wiring(seed)[0]
    cut = r.split(seed, block, k)
    rng = a.stream(seed, 71 + 2 * block, k)
    lag, orientation = int(rng.integers(3)), int(rng.integers(2))
    action = a.stream(seed, 72 + 2 * block, k)
    rw, h, order, left, right, last, flip = [
        a.stream(seed, 20 + 8 * block + k, j) for j in range(7)
    ]
    mode = int(flip.integers(2))
    signs = []
    for n in range(24):
        old, now = a.draw(rw, k % 2, links)
        history = z.Clock.observe(old, h, (2016, 2018))
        x, y, w, *other = order.permutation(6).tolist()
        scout = z.make(left, w, (2018, 2020), a.TRAIN, 0)
        desired = direction(signs, action.integers(2), k // 2 % 2)
        choices = []
        for cell in other:
            for _ in range(128):
                q = z.make(right, cell, (2018, 2020), a.TRAIN, 1)
                if e.polarity(q) == desired:
                    choices.append(q)
                    break
        assert len(choices) == 3
        final = tuple(z.make(last, j, (2020, 2026), a.TEST, 2) for j in (x, y))
        keys = [(int(t), mode) for t in now]
        s = v.Endpoint(z.Clock, None, keys, scout, tuple(choices), final)
        yield a.Board(k % 2, history, tuple(choices), final), scout, s
        selected = s.calls["same"][1][0]
        signs.append(e.polarity(choices[selected]))
        assigned = orientation ^ int(k >= 4 and n + 1 >= cut)
        probability = 0.42 if n < lag else e.TRUE[assigned ^ signs[n - lag]]
        if flip.random() < probability:
            mode ^= 1


def start(single=False):
    x = np.zeros((2, 3, 2, 2))
    x[0, : 1 if single else 3] = 1
    return x / x.sum()


def advance(state, ev, n, signs):
    # Move between unswitched and switched compartments before the mode transition.
    t = n + 1
    post = state * ev
    post /= post.sum()
    if t in r.CUTS:
        leaving = post[0] / (26 - (t - 6))
        post[1] += leaving[:, ::-1]
        post[0] -= leaving
    bits = [signs[n - j] if n >= j else None for j in range(3)]
    rates = np.array(
        [[0.42, 0.42] if bit is None else e.TRUE[[bit, 1 - bit]] for bit in bits]
    )
    rate = rates[None, :, :, None]
    return post * (1 - rate) + post[..., ::-1] * rate


def external(history):
    # 3 lags x 28 complete orientation paths x 2 hidden modes.
    state = np.broadcast_to(z.start() / 3, (3, 28, 2)).copy()
    for n, (ev, _) in enumerate(history):
        p = np.stack(
            [
                e.TRUE[e.HIGH[n + 1] ^ history[n - j][1]]
                if n >= j
                else np.full(28, 0.42)
                for j in range(3)
            ]
        )
        trans = np.stack([1 - p, p, p, 1 - p], -1).reshape(3, 28, 2, 2)
        state = np.einsum("lpi,lpij->lpj", state * ev, trans)
    state /= state.sum()
    result = np.zeros((2, 3, 2, 2))
    for i, (_, cut) in enumerate(z.PATHS):
        result[int(len(history) >= cut), :, e.HIGH[len(history), i]] += state[:, i]
    return result


def mode(state):
    return state.sum((0, 1, 2))


def replay(history):
    state = start()
    signs = []
    for n, (ev, sign) in enumerate(history):
        signs.append(sign)
        state = advance(state, ev, n, signs)
    return state


def audit(history, state, read):
    i = len(history) // 2
    ev, bit = history[i]
    initial = state.tobytes(), read(state)
    pairs = []
    for sign in (1 - bit, bit, 1 - bit, bit):
        history[i] = (ev, sign)
        s = replay(history)
        np.testing.assert_allclose(s, external(history), atol=1e-12, rtol=0)
        pairs.append((s.tobytes(), read(s)))
    assert pairs[1] == pairs[3] == initial and pairs[0] == pairs[2]
    return int(pairs[0][1] != initial[1])


def choose(p, mat, board):
    return e.compact(board, p[:, None] * mat)[0]


def validate(seed, k, counts):
    prior = z.law(counts[k % 2])
    history = []
    pending = []
    states = {
        key: start(key == "immediate")
        for key in ("memory", "immediate", "scrambled", "reverse", "blind")
    }
    signs = {k: [] for k in states}
    for board, scout, s in release(seed, 4, k):
        i, mat, choices, pool, _ = z.request(prior, board, scout, s)
        bit = e.polarity(board.options[i])
        state = states["memory"]
        ref = external(history)
        np.testing.assert_allclose(state, ref, atol=1e-12, rtol=0)
        out = {n: choose(mode(f), mat, board) for n, f in states.items()}
        out["direct"] = z.choose(choices, pool, mode(ref)[:, None] * mat)
        out["now"] = z.choose(choices, pool, mat)
        assert out["direct"] == out["memory"] == out["reverse"]
        n = len(history)
        test = n in (6, 12, 18)
        changed = (
            audit(
                history,
                state,
                lambda f, mat=mat, board=board: choose(mode(f), mat, board),
            )
            if test
            else 0
        )
        ev = mat.sum(1)
        for name, f in states.items():
            lagged = history[n - 3 + (2 - 2 * (n % 3))][1] if n >= 3 else bit
            signal = {"scrambled": lagged, "reverse": 1 - bit, "blind": None}.get(
                name, bit
            )
            signs[name].append(signal)
            states[name] = advance(f, ev, n, signs[name])
        history.append((ev, bit))
        diag = {
            "revision": int(test),
            "restored": changed,
            "changed": int(out["memory"] != out["now"]),
        }
        pending.append((s, out, {key: i for key in ARMS}, diag))
    return v.finish(pending, ARMS, r.split(seed, 4, k))


def batch(seed):
    counts = m.train(seed, z.Clock)
    return [validate(seed, k, counts) for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
