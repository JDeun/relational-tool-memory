"""Confidence routing for a delayed decision with an exact local certificate."""

import json

import numpy as np
import rtm_repair_memodaydory_moorlandshrike as b
from rtm_repair_memodaydory_moorlandshrike import a, advance, d, f, g, h, u, utility

SEEDS = range(258501001, 258501005)
ARMS = (*h.ARMS, "short")


def rollout(state, signs, channel, limit):
    # p(M=1)-p(M=0) after each of the two possible current replies.
    mass = channel @ u.mode(state)
    z = (
        channel[:, 1, None, None, None] * state[..., 1]
        - channel[:, 0, None, None, None] * state[..., 0]
    ) / mass[:, None, None, None]
    orientation = np.array([1.0, -1.0])
    diff = np.zeros(2)
    n = len(signs)
    for j in range(1, limit + 1):
        z = advance(z, n + j)
        diff = 0.16 * diff + 0.76 * (z[:, :, j - 1] @ orientation).sum(1)
        factor = np.full((3, 2), 0.16)
        for lag in range(j, 3):
            i = n + j - 1 - lag
            if i >= 0:
                factor[lag] += 0.76 * orientation * (1 - 2 * signs[i])
        z *= factor
        center = z.sum((1, 2, 3))
        yield (1 + center + np.array([[1], [-1]]) * diff) * 0.5, z, diff


def cap(z, diff, j, limit, curve, mass):
    fixed = z[:, :, :j].sum((1, 2, 3))
    pending = np.abs(z).sum((1, 3))
    total = 0.0
    for step in range(1, limit - j + 1):
        center = 0.5 * (1 + fixed * 0.16**step)
        distance = np.abs(diff) * 0.16**step
        radius = distance.copy()
        for ell in range(j, 3):
            # First step using the new direction is ell+1.
            delay = ell + 1 - j
            radius += (
                pending[:, ell]
                * 0.92 ** min(step, delay)
                * 0.16 ** max(0, step - delay)
            )
            if delay <= step:
                distance += (
                    pending[:, ell]
                    * 0.76
                    * 0.92 ** (delay - 1)
                    * 0.16 ** (step - delay)
                )
        # On a convex interpolant the maximum absolute slope is attained at an endpoint.
        lo = np.clip(
            np.floor(64 * (center - radius * 0.5 - 1.0e-11)).astype(int), 0, 63
        )
        hi = np.clip(
            np.floor(64 * (center + radius * 0.5 + 1.0e-11)).astype(int), 0, 63
        )
        slope = 64 * np.maximum(
            abs(curve[lo + 1] - curve[lo]), abs(curve[hi + 1] - curve[hi])
        )
        total += mass @ (distance * (slope + 1e-9))
    return total


def key(flag, n):
    return flag, min(3, 23 - n), int(n >= 6) + int(n >= 18)


def calibrate(samples, counts, curves):
    limits = {}
    for i, stream in enumerate(samples):
        signs = []
        state = u.start()
        clean = (i // 2) % 2
        for n, row in enumerate(stream):
            if n >= 22:
                break
            board, s, _, mat, _, _, bit, x = row
            cv = curves[board.flag, clean]
            tables = g.menu(
                h.z.law(counts[board.flag]),
                board,
                s.scout.cell,
                int(x[2]),
                (1, 1, 1 - clean),
            )
            _, deltas = b.predict(
                state, signs, cv, tables[0].sum(2), min(3, 23 - n), False
            )
            flip = (
                np.sign(deltas[0]) != np.sign(sum(deltas))
                or min(abs(deltas[0]), abs(sum(deltas))) <= f.EPS
            )
            group = key(board.flag, n)
            limits[group] = max(limits.get(group, 0.0), abs(deltas[0]) if flip else 0.0)
            signs.append(bit)
            state = u.step(state, mat.sum(1), signs)
    return limits


def select(state, signs, cv, tabs, bits, pool, limits=None):
    curve, flag = cv
    n = len(signs)
    limit = min(3, 23 - n)
    channel = tabs[0].sum(2)
    mass = channel @ u.mode(state)
    total = np.zeros(2)
    strict = limit
    early = None
    threshold = limits.get(key(flag, n), np.inf) if limits is not None else np.inf
    for j, (p, z, diff) in enumerate(rollout(state, signs, channel, limit), 1):
        total += np.interp(p, utility.GRID, curve) @ mass
        margin = abs(total[0] - total[1])
        if j == limit or margin > cap(z, diff, j, limit, curve, mass) + 1e-10:
            strict = j
            break
        if j == 1 and margin > threshold + 1e-10:
            early = f.rank(total[list(bits[:2])])
    exact = f.rank(total[list(bits[:2])])
    if limits is None:
        return exact, {}
    # Audit after decision. Full expansion is never supplied to the selector.
    decision = exact if early is None else early
    ref, _ = b.predict(state, signs, curve, channel, limit, False)
    assert exact == f.rank(ref[list(bits[:2])])
    return decision, {
        "available": limit,
        "used": strict if early is None else 1,
        "strict": strict,
        "branch": int(early is not None),
        "error": int(decision != exact),
        "regret": round(1e9 * (ref.max() - ref[bits[decision]])),
    }


def validate(seed, k, counts, curves, widths, limits):
    cfg = {(i, j): (curves[i, j], i) for i in range(2) for j in range(2)}
    traces = [
        h.collect(seed, 4, k, counts, cfg, lambda *args, t=t: select(*args, limits=t))
        for t in (limits, None)
    ]
    for sel in (
        lambda s, l, c, t, b, p: (b[:2].index(0), {}),
        lambda s, l, c, t, b, p: (b[:2].index(1), {}),
        b.myopic,
    ):
        traces.append(h.collect(seed, 4, k, counts, curves, sel))
    return g.compare(
        h.sessions(traces, widths, ARMS[len(h.BASE) :]), ARMS, "analytic", seed, k
    )


def fit(seed):
    counts = u.m.train(seed, h.z.Clock)
    samples = d.b.training(seed, counts)
    curves = utility.table(samples, counts)
    assert np.min(np.diff(curves, n=2, axis=2)) >= -1e-12
    return counts, curves, d.c.calibrate(samples), calibrate(samples, counts, curves)


def batch(seed):
    params = fit(seed)
    return [validate(seed, k, *params) for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
