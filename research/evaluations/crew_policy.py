"""Backward induction for two complementary station assignments.

Only probabilities enter the planner. The first action observes no reply,
the first station observes R, and the second station observes R, Y and F.
Table indices after the batch axis follow (action, R, Y, F) in that order.
"""

import numpy as np

_TIE = 1e-10
# Final axes are the observed first partner station Y and our own first F.
_FIRST = (np.arange(2)[:, None] != np.arange(2)).astype(np.float64)


def _numeric(name, value, shape):
    x = np.asarray(value)
    if x.shape != shape or x.dtype.kind not in "biuf":
        raise ValueError(f"{name} must be real with shape {shape}")
    if not np.isfinite(x).all():
        raise ValueError(f"{name} must be finite")
    return x


def _validate(r, y, z, costs):
    r = np.asarray(r)
    if r.ndim != 2 or r.shape[1] != 3:
        raise ValueError("r must have shape (batch, 3)")
    root = r.shape
    r = _numeric("r", r, root)
    y = _numeric("y", y, (*root, 2))
    z = _numeric("z", z, (*root, 2, 2, 2))
    costs = _numeric("costs", costs, root)
    if any(((p < 0) | (p > 1)).any() for p in (r, y, z)):
        raise ValueError("Probabilities must be in [0, 1]")
    if (costs < 0).any():
        raise ValueError("Costs must be nonnegative")
    return tuple(v.astype(np.float64, copy=False) for v in (r, y, z, costs))


def _policy(name, table, shape, limit):
    x = _numeric(name, table, shape)
    if x.dtype.kind not in "biu" or (x < 0).any() or (x >= limit).any():
        raise ValueError(f"{name} must contain integer codes 0 through {limit - 1}")
    return x.astype(np.intp, copy=False)


def _pick(values):
    """First code whose conditional expected utility is within tolerance."""
    return (values >= values.max(axis=-1, keepdims=True) - _TIE).argmax(-1)


def _value_at_first(y, z, g):
    # Final success requires the partner to take the opposite station.
    success = np.where(g == 0, z, 1.0 - z)
    utility = _FIRST + (1.0 + _FIRST) * success
    return (1.0 - y[..., None]) * utility[..., 0, :] + y[..., None] * utility[..., 1, :]


def _value_at_root(r, costs, first_values, f):
    chosen = np.take_along_axis(first_values, f[..., None], axis=-1)[..., 0]
    return (1.0 - r) * chosen[..., 0] + r * chosen[..., 1] - costs


def solve(r, y, z, costs):
    """Plan with P(R=1|a), P(Y=1|a,R), P(Z=1|a,R,Y,do(F)) and costs.

    Return first action, F and G tables, and net value for each initial
    action with the returned downstream policy. Ties within 1e-10 utility
    at each decision favor smaller codes, even on unreachable branches.
    """
    r, y, z, costs = _validate(r, y, z, costs)
    # Given Y,F, a second success is worth two if the first was successful.
    g = _pick((1.0 + _FIRST[..., None]) * np.stack((z, 1.0 - z), axis=-1))
    first_values = _value_at_first(y, z, g)
    f = _pick(first_values)
    ev = _value_at_root(r, costs, first_values, f)
    return _pick(ev), f, g, ev


def score_policy(r, y, z, costs, a, f, g):
    """Integrate a fixed policy under the supplied law without replanning."""
    r, y, z, costs = _validate(r, y, z, costs)
    a = _policy("a", a, (len(r),), 3)
    f = _policy("f", f, y.shape, 2)
    g = _policy("g", g, z.shape, 2)
    ev = _value_at_root(r, costs, _value_at_first(y, z, g), f)
    return ev[np.arange(len(r)), a]
