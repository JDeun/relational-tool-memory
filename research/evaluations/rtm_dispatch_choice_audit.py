"""Verify a one-bit dispatch strategy by optimal repair mass on each branch."""

import numpy as np

_TOL = 1e-11
# Probe returns, indexed by skip, sender, receiver, loop and then AA, AB, BA, BB.
_BITS = np.array([[0, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 0, 1]], dtype=bool)
_FAILURE = np.array([1.0, 1.0, 2.0, 2.0])


def _minimum(branch):
    # This is joint mass, so an impossible outcome contributes zero. A repair
    # can recover the matching standards, AB alone or BA alone.
    mass = branch.sum(-1)
    exact = np.maximum(
        branch[..., 0] + branch[..., 3], np.maximum(branch[..., 1], branch[..., 2])
    )
    return np.minimum(0.65 * mass[..., None], (mass - exact)[..., None] * _FAILURE)


def check(prob, decisions, risk):
    """Return the largest cost or optimality error. Any tied minimizer is valid."""
    p, d, r = map(np.asarray, (prob, decisions, risk))
    if (
        p.shape[-1:] != (4,)
        or not p.size
        or p.dtype.kind != "f"
        or r.shape != p.shape
        or r.dtype.kind != "f"
        or d.shape != (*p.shape, 3)
        or d.dtype.kind not in "iu"
        or np.any(d < 0)
        or np.any(d > 3)
    ):
        raise ValueError(
            "Expected state probabilities, four strategy triples and four risks"
        )
    p, r = p.astype(float, copy=False), r.astype(float, copy=False)
    if (
        not np.isfinite(p).all()
        or not np.isfinite(r).all()
        or np.any(p < 0)
        or np.any(p > 1)
        or np.max(np.abs(p.sum(-1) - 1)) > _TOL
    ):
        raise ValueError("Invalid probabilities or nonfinite risk")

    # Charge the chosen policy directly in each of the four worlds.
    probe, zero, one = np.moveaxis(d, -1, 0)
    actual = 0.06 * (probe != 0)
    for state, correct in enumerate((0, 1, 2, 0)):
        repair = np.where(_BITS[probe, state], one, zero)
        cost = np.where(repair == 3, 0.65, (repair != correct) * _FAILURE)
        actual += p[..., state, None] * cost

    # Minimize each branch separately without enumerating action pairs.
    best = _minimum(p)
    for bit in _BITS[1:]:
        best = np.minimum(best, 0.06 + _minimum(p * bit) + _minimum(p * ~bit))
    gap = float(max(np.max(np.abs(actual - r)), np.max(np.abs(actual - best))))
    if gap > _TOL:
        raise ValueError(f"Dispatch strategy cost or regret error {gap}")
    return gap
