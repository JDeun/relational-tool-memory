"""R6908. Score a single display and bound all per-language scalar cuts."""

import numpy as np
import rtm_repair_dispatch_data as d
import rtm_repair_dispatch_verify as audit
import rtm_repair_singlebias_policy as src

io, PINS = src.io, src.PINS
LOCK = "19b191bcee40a3b4ed611fcac4a07f834962ef09e7f8414f0d33f5e0e08ae717"
COMMIT = "eab428cb0c9f93597c587b0632f68795fdbea11b"
DEST = src.file(6908, "score")


def expected(mass, choice, side):
    if choice.shape != (2, 8, 2, 2, 48, 4) or not np.isin(choice, [-1, 0, 1]).all():
        raise ValueError("Bad single-display forecast")
    rate = np.zeros((2, 8, 2, 3, 4, 48))
    for s, t in np.ndindex(2, 4):
        hit = (1 + choice[:, :, :, s] * d.SIGNS[t, side, None]) / 2
        rate += np.einsum("mrots,chs->mrocht", hit, mass[s, :, :, t]) / 2
    np.testing.assert_array_equal(rate[:, :, :, :, 0], rate[:, :, :, :, 3])
    return rate


def sweep(values, weights):
    if (
        values.size == 0
        or weights.shape != values.shape
        or not np.isfinite([values, weights]).all()
    ):
        raise ValueError("Missing margin or target mass")
    x = values.ravel()
    ix = np.argsort(-x, kind="stable")
    gain = np.cumsum(weights.ravel()[ix])
    end = np.r_[np.diff(x[ix]) != 0, True]
    return 0.5 + max(0.0, float(gain[end].max()))


def ceiling(mass, raw, lang, side):
    # Start all B. Moving a tied block across the cut adds the A minus
    # B target mass for its state, averaged over roles, cases and displays.
    delta = d.SIGNS[:, side].T @ mass[:, :, 0].mean((0, 1))
    result = np.empty((2, 2))
    for m, k in np.ndindex(2, 2):
        idx = lang == k
        a = raw[m][:, idx]
        w = np.broadcast_to(delta[idx], a.shape) / (2 * idx.sum())
        result[m, k] = sweep(a, w)
    return result


def screen(rate, masks, bound):
    full = rate[:, :, :, :, 0].mean((2, 3))
    mean = full.mean(-1)

    def gap(x):
        y = x.mean(-1)
        return y[:, 0] - y[:, 1:6].max(-1)

    margin = gap(full)
    leave = np.stack([gap(full[:, :, mask]) for mask in masks])
    return {
        "mean": mean,
        "gap": margin,
        "leave": leave,
        "unique": (margin >= 0.01 - 1e-12) & (leave.min(0) > 1e-12),
        "ceiling": bound,
        "ceilingGap": bound.mean(-1) - mean[:, 1:6].max(-1),
        "relationGain": (rate[:, 0, :, :, 0] - rate[:, 0, :, :, 1]).mean((1, 3)),
        "repairGain": (rate[:, 0, :, :, 3] - rate[:, 0, :, :, 2]).mean((1, 3)),
    }


def report():
    if LOCK != PINS[6907]:
        raise ValueError("Wrong forecast")
    p = io.load(src.DEST, LOCK)
    old = io.load(d.file(6902, "score"), PINS[6902])
    data = io.load(d.DEST, PINS[6898])
    mass = audit.transitions(data["flip"])
    rate = expected(mass, p["choice"], old["side"])
    bound = ceiling(mass, p["raw"], p["lang"], old["side"])
    return {
        "run": 6908,
        "registration": src.REG,
        "freeze": LOCK,
        "commit": COMMIT,
        "sources": [PINS[i] for i in (6898, 6902, 6907)],
        "methods": src.METHODS,
        "layout": "Expected hit by backbone, method, display, relation, mode, ticket. Five no-extra-forward controls. Language ceilings use target labels and do not constitute test performance.",
    }, {"rate": rate, **screen(rate, old["masks"], bound)}


if __name__ == "__main__":
    io.save(DEST, *report())
