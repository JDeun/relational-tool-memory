"""R7615. Integrate blind single-check decisions over intact, damaged and swapped histories."""

import numpy as np
import rtm_repair_memoprobe_policy as p
from rtm_repair_memobind_score import holm
from rtm_repair_memoselect_policy import choose

io, PINS, src = p.io, p.PINS, p.src
LOCK = "dfca02e2a26a8913ada649ffc1ac57ece8f48ec8f0e770486f402da6a73b9382"
COMMIT = "7f5365838bb3db4ec3d8afd42d9a935503f6aa7f"
DEST = src.file(7615, "score")
METHODS = (
    "post",
    "none",
    "random",
    "first",
    "last",
    "confirmed",
    "both",
    "pre",
    "vector",
    "external",
    "direct",
    "mean cosine",
    "confirmed cosine",
    "post final",
    "none final",
)
# Two worlds, two check half-weights, two half-points, three causes of six units.
DEN = 2 * 2 * 2 * 3 * 6


def population(i, rule):
    t = i % 4 * 2 + rule
    rest = [u for u in range(8) if u // 2 != t // 2]
    return t, [t, t ^ 1, t, *rest], [t, t, t ^ 1, *rest]


def integrate(z):
    actions, full, bank = z["actions"], z["full"], z["bank"]
    points = np.zeros((2, 32, 8, 3, 15), np.int64)
    mismatches = np.zeros((3, 4), np.int64)
    weights = np.array([6, 3, 3, 1, 1, 1, 1, 1, 1])
    causes = np.array([0, 1, 1, 2, 2, 2, 2, 2, 2])
    for i, r in np.ndindex(32, 2):
        t, first, second = population(i, r)
        x = actions[:, i].transpose(2, 3, 0, 1, 4, 5)
        f = full[:, i].transpose(2, 3, 0, 1, 4)
        old = x[first, second, :, :, 0, 0]
        q = z["pick"][i, first, second]
        w = np.broadcast_to(q[:, None], (9, 15)).copy()
        w[:, 2:5] = [1, 2, 0]
        for side in (0, 1):
            current = bank[i // 4, side]
            change = current[(first, second)[side]] != current[t]
            a, b = (t, second) if side == 0 else (first, t)
            single = 3 + side
            act = 1 + side + 2 * change
            # Advanced indices select a single action for each of nine histories.
            v = x[a, b, :, :, :, act]
            sign = np.empty((9, 2, 8, 15), np.int64)
            sign[..., :5] = v[..., 0, None]
            sign[..., 1] = old
            sign[..., 5] = x[a, b, :, :, 0, single]
            sign[..., 6] = x[a, b, :, :, 0, 0]
            sign[..., 7:11] = v[..., 1:]
            cos = z["margin"][i]
            verified = cos[side, t]
            both = (cos[0, a] + cos[1, b]) / 2
            sign[..., 11] = choose(np.where(change, verified, both))[:, None, None]
            sign[..., 12] = choose(verified)
            sign[..., 13] = f[a, b, :, :, act]
            sign[..., 14] = f[first, second, :, :, 0]
            mass = weights[:, None] * (w if side == 0 else 2 - w)
            score = (1 + (1 - 2 * r) * sign) * mass[:, None, None, :]
            for c in range(3):
                mask = causes == c
                points[:, i, :, c] += score[mask].sum(0)
                mismatches[c] += (mass[mask][:, [0, 2, 3, 4]] * change[mask, None]).sum(
                    0
                )
    return points, mismatches / (32 * 2 * 2 * 6)


def decision(points, controls=None):
    original = controls is None
    thresholds = np.array([2] + [1] * 6 + [4] * 5 if original else controls)
    k = len(thresholds)
    mix = points.sum(3)
    contrasts = mix[..., :1] - mix[..., 1 : 1 + k]
    language = contrasts.reshape(2, 32, 2, 4, k).sum((1, 3))
    groups = contrasts.reshape(2, 8, 4, 8, k).sum((2, 3))
    flip = 1 - 2 * ((np.arange(256)[:, None] >> np.arange(8)) & 1)
    null = flip @ groups
    gain = groups.sum(1)
    raw = (abs(null) >= abs(gain[:, None])).mean(1)
    adjust = holm(raw)
    unit = DEN * 32 * 8
    good = points[:, :, :, 0, :].sum((1, 2))
    safe = (
        (good[:, 0] - good[:, 1]) * 200 >= -(unit // 3)
        if original
        else np.ones(2, dtype=bool)
    )
    final = (mix[..., -2] - mix[..., -1]).sum((1, 2)) >= 0
    ok = (
        (gain * 200 >= thresholds * unit)
        & (language > 0).all(1)
        & (raw <= 0.05)
        & (safe & final)[:, None]
    )
    return {
        "p": raw,
        "adjusted": adjust,
        "jointP": raw.max(),
        "passed": ok,
        "safe": safe,
        "preserve": final,
        "language": language / (unit // 2),
        "groups": groups / (unit // 8),
    }


def evaluate(z):
    points, detect = integrate(z)
    by = points.sum((1, 2)) / (32 * 8 * (DEN // 3))
    return dict(byCause=by, expected=by.mean(1), detect=detect, **decision(points))


def report():
    if LOCK != PINS[7614]:
        raise ValueError("Changed freeze")
    return {
        "run": 7615,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": METHODS,
        "layout": "Uniform causes intact, one substitution, foreign pair. Detection by less familiar, random, first and latest check. Two-sided family flips, intersection-union maximum p and Holm-adjusted individual values.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
