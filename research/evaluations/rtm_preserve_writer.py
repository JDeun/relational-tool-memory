"""Edit the last MLP through least-squares changes to its small parameter vector."""

import numpy as np
from rtm_preserve_project import basis, update

MODES = (
    "select",
    "plain",
    "all",
    "shuffle",
    "soft",
    "conflict",
    "ridge",
    "refit",
    "frozen",
    "kernel",
)


def target(base, belief):
    m = 4.0 * np.asarray(belief) - 2
    return np.r_[m, m, base[16:]]


def initial(x, base, belief):
    return update(x, target(base, belief) - base, [], "plain")


def external(x, e, r):
    # Independent dual calculation, only for full rank cases in this experiment.
    if np.linalg.matrix_rank(r) == r.shape[1]:
        return np.zeros(r.shape[1])
    if np.linalg.matrix_rank(r) != len(r):
        raise ValueError("dependent rows")
    y = x - (x @ r.T) @ np.linalg.solve(r @ r.T, r)
    return y.T @ np.linalg.solve(y @ y.T, e)


def edit(x, base, w, old, new, mode):
    if mode not in MODES:
        raise ValueError(mode)
    delta = np.flatnonzero(np.asarray(old) != np.asarray(new))
    if not len(delta) or mode == "frozen":
        return w.copy()
    if mode == "refit":
        return initial(x, base, new)
    rows = np.r_[delta, delta + 8]
    keep = np.ones(24, dtype=bool)
    keep[rows] = False
    r = x[keep]
    z = x[rows]
    e = target(base, new)[rows] - base[rows] - z @ w
    if mode == "kernel":
        return w + external(z, e, r)
    if mode == "all":
        return w + update(z, e, x, "project")
    if mode == "shuffle":
        # First cyclic shift which releases the same number of unrelated filters.
        shift = next(j for j in range(1, 8) if keep[(delta + j) % 8].all())
        keep = np.r_[np.roll(keep[:8], shift), np.roll(keep[8:16], shift), keep[16:]]
        return w + update(z, e, x[keep], "project")
    if mode == "soft":
        inc = update(z, e, [], "plain")
        b = basis(r)
        a = b @ inc
        use = np.abs(a) > 0.1 * np.linalg.norm(inc)
        return w + inc - 0.5 * (a[use] @ b[use])
    if mode == "conflict":
        ref = r.T @ (target(base, old)[keep] - base[keep] - r @ w)
        return w + update(z, e, ref[None, :], "conflict")
    return w + update(z, e, r, "project" if mode == "select" else mode)
