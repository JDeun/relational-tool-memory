"""R7725. Choose verification timing for record recovery or relation prediction."""

import numpy as np
import rtm_repair_memopairvalue_policy as prev
import rtm_repair_memoselective_data as src
from rtm_repair_memocaution_policy import regime
from rtm_repair_memodepend_policy import execute

io, PINS = src.io, src.PINS
REG = "08ee95c8ad3aa6cf1b80eac888b97c70568a7d41"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memopairgoal-{label}.json"


DEST = file(7725, "policy")
METHODS = (
    "mixed relation",
    "fixed relation",
    "mixed records",
    "fixed records",
    "early hold",
    "early mixed relation",
    "alternate MAP",
)
BITS = prev.BITS
EPS = 1.0e-12
RATES = (0.06, 0.18, 0.32, 0.44)


def simulate():
    rng = np.random.Generator(np.random.PCG64(772501))
    cases = []
    for p in (0.1, 0.2, 0.35, 0.05, 0.15, 0.30, 0.40):
        for c in regime(p):
            q = np.stack((1 - 2 * p + c, p - c, p - c, c), 1)
            np.testing.assert_allclose(q @ BITS, p)
            a = rng.integers(0, 4, size=256)
            u = rng.random((256, 64))
            delta = (u[..., None] >= q.cumsum(-1)[None, :, :3]).sum(-1)
            b = a[:, None] ^ np.bitwise_xor.accumulate(delta, axis=1)
            cases.append((p, c, BITS[a], BITS[b]))
    return tuple(map(np.stack, zip(*cases, strict=True)))


def laws(rates):
    p = np.array(rates)[:, None]
    if p.size == 0 or not ((p > 0) & (p < 0.5)).all():
        raise ValueError("Bad change rates")
    c = np.column_stack([np.zeros_like(p), p * p, p])
    return np.stack([1 - 2 * p + c, p - c, p - c, c], -1)


def reset(state):
    return (15 * state + state.mean(axis=2, keepdims=True)) / 16


def predict(state, transition):
    return np.einsum("nrki,rkij->nrkj", reset(state), transition)


def update(state, side, observed):
    m = state * (BITS[:, side] == observed[:, None])[:, None, None, :]
    den = m.sum((1, 2, 3), keepdims=True)
    if not (den > 0).all():
        raise ArithmeticError("Zero likelihood")
    return m / den


def values(state, forecast, law):
    # Current left is known. For a split, maximize after marginalizing
    # rate and regime, not separately in each hidden environment.
    now = state.sum((1, 2)).max(-1)
    later = forecast.sum((1, 2)).reshape(-1, 2, 2).max(1).sum(1)
    moved = reset(state)
    stay = np.einsum("nrki,rk->n", moved, law[:, :, 0])
    # For an early second check group by the right value that would
    # be seen now, then compare equal versus opposite parity next tick.
    mass = np.einsum("nrki,rkd->nid", moved, law).reshape(-1, 2, 2, 4).sum(1)
    parity = np.stack([mass[:, :, [0, 3]].sum(2), mass[:, :, [1, 2]].sum(2)], axis=-1)
    return np.stack([now + later, 1 + stay, 1 + parity.max(2).sum(1)], axis=-1)


def best(state, side, last):
    yes = state.sum((1, 2)) @ BITS[:, side]
    return np.where(abs(yes - 0.5) <= EPS, last, yes > 0.5)


def play(start, truth, rates, goal):
    if goal not in ("records", "relation", "early"):
        raise ValueError("Invalid objective")
    n, times = truth.shape[:2]
    if times % 2 or truth.shape != (n, times, 2) or start.shape != (n, 2):
        raise ValueError("Invalid pair stream")
    law = laws(rates)
    trans = law[..., np.bitwise_xor.outer(np.arange(4), np.arange(4))]
    initial = np.eye(4)[start @ np.array([2, 1])]
    state = np.broadcast_to(initial[:, None, None], (n, len(rates), 3, 4)) / (
        3 * len(rates)
    )
    last = start.copy()
    pred = np.empty_like(truth)
    obs = np.full_like(pred, -1)
    reverse = np.zeros((n, times), bool)
    estimate = np.empty((n, times // 2, 3))
    for t in range(0, times, 2):
        obs[:, t, 0] = last[:, 0] = truth[:, t, 0]
        left = update(predict(state, trans), 0, last[:, 0])
        next_state = predict(left, trans)
        val = values(left, next_state, law)
        estimate[:, t // 2] = val
        early = val[:, 1 if goal == "records" else 2] > val[:, 0] + EPS
        if goal == "early":
            early[:] = True
        later = ~early
        pred[:, t, 0] = last[:, 0]
        pred[:, t, 1] = best(left, 1, last[:, 1])
        # Only one right observation per pair, at the selected time.
        last[:, 1] = truth[np.arange(n), t + later.astype(int), 1]
        obs[early, t, 1] = pred[early, t, 1] = last[early, 1]
        obs[later, t + 1, 1] = last[later, 1]
        pred[:, t + 1] = last
        state = next_state
        if early.any():
            state[early] = predict(update(left[early], 1, last[early, 1]), trans)
            if goal != "records":
                one = (BITS[None, :, :] != last[early, None, :]).sum(-1) == 1
                flip = (state[early].sum((1, 2)) * one).sum(1)
                reverse[early, t + 1] = flip > 0.5 + EPS
        if later.any():
            state[later] = update(next_state[later], 1, last[later, 1])
            pred[later, t + 1, 0] = best(state[later], 0, last[later, 0])
    return pred, obs, reverse, estimate


def compare(start, truth):
    fixed = (0.2,)
    runs = [
        play(start, truth, r, g)
        for g in ("relation", "records")
        for r in (RATES, fixed)
    ]
    early = play(start, truth, RATES, "early")
    old, _, saved, _ = prev.compare(start, truth)
    np.testing.assert_array_equal(old[:, :, 0], runs[3][0])
    np.testing.assert_array_equal(saved[:, :, 0], runs[3][1])
    np.testing.assert_array_equal(old[:, :, 3], early[0])
    empty = np.zeros_like(early[2])
    pick = np.stack([*(v[0] for v in runs), old[:, :, 3], early[0], old[:, :, 1]], 2)
    obs = np.stack([*(v[1] for v in runs), saved[:, :, 3], early[1], saved[:, :, 1]], 2)
    reverse = np.stack([*(v[2] for v in runs), empty, early[2], empty], 2)
    double = obs[:, ::2, :, 1] != -1
    flags = obs != -1
    np.testing.assert_array_equal(flags[:, ::2].sum(-1) + flags[:, 1::2].sum(-1), 2)
    np.testing.assert_array_equal(pick[flags], obs[flags])
    values_ = np.stack([v[3] for v in runs], 2)
    return pick, double, obs, reverse, values_


def policy(d, items):
    responses = execute(items)
    np.testing.assert_array_equal(responses, d["runs"][:, :, 0])
    if (responses[..., 1] == responses[..., 2]).any():
        raise ValueError("Ambiguous verification")
    rate, joint, start, truth = simulate()
    pick, double, observed, reverse, estimate = map(
        np.stack,
        zip(*(compare(a, b) for a, b in zip(start, truth, strict=True)), strict=True),
    )
    return {
        "rate": rate,
        "joint": joint,
        "start": start,
        "truth": truth,
        "pick": pick,
        "double": double,
        "observed": observed,
        "reverse": reverse,
        "estimate": estimate,
        "responses": responses,
        "methods": np.array(METHODS),
    }


def report():
    return {
        "run": 7725,
        "registration": REG,
        "sources": [PINS[7719]],
        "layout": "49 settings, 256 paths, 64 times, 7 policies. Reverse flips the predicted relation only. Estimates for first four policies by pair are split, early records and early relation values.",
    }, policy(io.load(src.DEST, PINS[7719]), src.factories())


if __name__ == "__main__":
    io.save(DEST, *report())
