"""R7667. Exact multinomial audit of transferring the trusted source across tools."""

from math import comb

import numpy as np
from rtm_repair_apimemo_verify import _check

# q in tenths. One event has 10 * 100 * 100 equiprobable elementary outcomes.
_Q = (9, 5, 1)
_UNIT = 100000
_DOUBLE = 10 * 39**2


def _same(q):
    # Both tools disagree internally. The two reliable sources coincide when
    # both winners are favored, or both disfavored, if the regimes match.
    return q * (31**2 + 8**2) + (10 - q) * 2 * 31 * 8


def _history(q):
    """Expand eight independent ternary increments using integer coefficients."""
    plus = _same(q)
    minus = _DOUBLE - plus
    stay = _UNIT - _DOUBLE
    mass = [0] * 17
    for active in range(9):
        ways = comb(8, active) * stay ** (8 - active)
        for n in range(active + 1):
            mass[8 + 2 * n - active] += (
                ways * comb(active, n) * plus**n * minus ** (active - n)
            )
    if sum(mass) != _UNIT**8:
        raise ArithmeticError("Incomplete history distribution")
    return mass


def _restore():
    # Zero conflicts contribute .61*.57 (random side checked).
    # One conflict contributes 2*.39*.57 (always check the conflict).
    # In either case the unverified tool must have two correct observations.
    fixed = 10 * (61 + 2 * 39) * 57
    denominator = 2 * _UNIT**8
    restored = np.empty((3, 3, 5))
    for i, past in enumerate(_Q):
        mass = _history(past)
        follow = 2 * sum(mass[9:]) + mass[8]
        for j, now in enumerate(_Q):
            same = _same(now)
            other = _DOUBLE - same
            adaptive = (follow * same + (denominator - follow) * other) / denominator
            restored[i, j] = (
                fixed + np.array([adaptive, _DOUBLE / 2, same, other, max(same, other)])
            ) / _UNIT
    return restored


def _clean(vote):
    v = np.asarray(vote)
    if (
        v.shape != (2, 64, 8, 4, 18)
        or v.dtype.kind != "i"
        or not np.isin(v, (-1, 0, 1)).all()
    ):
        raise ValueError("Malformed two-tool decisions")
    # The four worlds and the four display orientations have identical parity.
    parity = np.array([1, -1, -1, 1])
    truth = np.outer(np.tile(parity, 2), parity)
    return (1 + (v * truth[None, None, :, :, None]).mean((1, 2, 3))) / 2


def verify(x, z, y):
    follow = np.array([0.0] * 8 + [0.5] + [1.0] * 8)
    _check({"follow": z["follow"]}, {"follow": follow})
    restore = _restore()
    clean = _clean(x["vote"])
    # The trusted side cannot be wrong. A failure on the remaining side
    # flips the parity and interchanges success and failure, preserving ties.
    weight = restore[..., None, None]
    response = clean * weight + (1 - clean) * (1 - weight)
    calls = np.asarray(y["calls"])
    if calls.dtype.kind not in "fiu":
        raise ValueError("Invalid intervention counts")
    result = {
        "restore": restore,
        "calls": np.full(restore.shape, 3, dtype=calls.dtype),
        "response": response,
    }
    _check({k: y[k] for k in result}, result)
    return result


def report():
    import rtm_repair_memonumeric_data as src
    import rtm_repair_memotransfer_policy as p

    x = p.io.load(src.file(7659, "policy"), p.PINS[7659])
    z = p.io.load(p.file(7665, "policy"), p.PINS[7665])
    y = p.io.load(p.file(7666, "score"), p.PINS[7666])
    return {
        "run": 7667,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (7659, 7665, 7666)],
        "layout": "Integer multinomial expansion over eight audits. Resolve zero, one and two conflicts separately, then transfer restoration to eighteen response methods.",
    }, verify(x, z, y)


if __name__ == "__main__":
    import rtm_repair_memotransfer_policy as p

    p.io.save(p.file(7667, "verify"), *report())
