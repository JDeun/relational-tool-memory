"""R7652. Verify the value of audit histories and the constrained optimum."""

from fractions import Fraction

import numpy as np
from rtm_repair_apimemo_verify import _check

_FLAGS = np.array([[54, 6, 6, 14], [42, 18, 18, 2]], dtype=np.int64)
_UNIT = 80**4


def _histories():
    words = np.array(list(np.ndindex(4, 4, 4, 4)))
    mass = _FLAGS[:, words].prod(axis=-1)
    np.testing.assert_array_equal(mass.sum(axis=1), _UNIT)
    return mass


def _bayes(h, l):
    # For actions zero and one, use restoration rates in fortieths.
    # Compare *unnormalized* utilities before summing across histories.
    zero = 31 * h + 33 * l
    one = 37 * h + 31 * l
    choice = np.where(one == zero, 0.25, (one > zero).astype(float))
    ceiling = np.maximum(zero, one).sum() / (40 * (h.sum() + l.sum()))
    return choice, ceiling


def _dual(h, l):
    # The gain in units of 1/(40*80**4) is sum((3h-l)*a).
    # Price an L-use at lambda and minimize the convex piecewise-linear
    # bound over its nonnegative breakpoints, using exact fractions.
    profit = 3 * h - l
    budget = _UNIT // 4
    prices = {Fraction(0)}
    prices.update(
        Fraction(int(c), int(w)) for c, w in zip(profit, l, strict=True) if c > 0
    )

    def bound(price):
        residual = profit * price.denominator - l * price.numerator
        surplus = int(np.maximum(residual, 0).sum())
        return price * budget + Fraction(surplus, price.denominator)

    price = min(prices, key=bound)
    residual = profit * price.denominator - l * price.numerator
    active = residual > 0
    equal = residual == 0
    choice = active.astype(float)
    if price > 0:
        remaining = budget - int(l[active].sum())
        equal_mass = int(l[equal].sum())
        if not 0 <= remaining <= equal_mass or equal_mass == 0:
            raise ArithmeticError(
                "Dual price does not support a feasible tie allocation"
            )
        choice[equal] = remaining / equal_mass
    if (
        l @ choice / _UNIT > 0.25 + 1e-12
        or h @ choice / _UNIT < 0.25 - 1e-12
        or np.any((profit <= 0) & (choice > 0))
    ):
        raise ArithmeticError("Invalid constrained allocation")
    # With a=0 for every history, average restoration is (31+33)/80.
    return choice, 0.8 + float(bound(price)) / (40 * _UNIT)


def _audit(action, mass):
    if (
        action.shape != (5, 256, 256, 4)
        or action.dtype != np.float64
        or not np.isfinite(action).all()
        or action.min() < 0
        or action.max() > 1
    ):
        raise ValueError("Invalid probability of a second check")
    h, l = mass
    recent, recent_bound = _bayes(h, l)
    protected, dual_bound = _dual(h, l)
    upper = np.empty((5, 3))
    for k in range(5):
        # k/4 equals the probability of an unchanged source environment.
        high = np.outer(k * h + (4 - k) * l, h)
        low = np.outer((4 - k) * h + k * l, l)
        both, full_bound = _bayes(high, low)
        upper[k] = full_bound, recent_bound, dual_bound
        np.testing.assert_allclose(action[k, :, :, 0], both, rtol=0, atol=1e-12)
    shared = np.column_stack((recent, protected, np.full(256, 0.25)))
    np.testing.assert_allclose(
        action[..., 1:],
        np.broadcast_to(shared, action[..., 1:].shape),
        rtol=0,
        atol=1e-12,
    )
    return upper


def _clean(x):
    v = np.asarray(x["vote"])
    if (
        v.shape != (2, 64, 8, 4, 17)
        or v.dtype.kind != "i"
        or not np.isin(v, (-1, 0, 1)).all()
    ):
        raise ValueError("Unexpected initial predictions")
    earned = np.zeros((2, 17), dtype=np.int64)
    for context, (_, a, b) in enumerate(np.ndindex(2, 2, 2)):
        for world, (left, right) in enumerate(np.ndindex(2, 2)):
            target = 1 - 2 * (left ^ right ^ a ^ b)
            earned += (1 + target * v[:, :, context, world]).sum(1)
    return earned / (2 * 64 * 8 * 4)


def _evaluate(action, mass, clean):
    # First integrate both four-event histories. Then replay each of the
    # four present error patterns and both equiprobable first checks.
    law = mass / _UNIT
    avg = np.einsum("oi,tijm,cj->tocm", law, action, law, optimize=True)
    restore = np.zeros_like(avg)
    calls = np.zeros_like(avg)
    for current in range(2):
        for pair, (left, right) in enumerate(np.ndindex(2, 2)):
            weight = _FLAGS[current, pair] / 160
            for bad, other in ((left, right), (right, left)):
                a = avg[:, :, current]
                second = a if bad else (1 - a) / 3
                calls[:, :, current] += weight * (1 + second)
                restore[:, :, current] += weight * (second if other else 1)
    np.testing.assert_allclose(calls, 1.25, atol=1e-12, rtol=0)
    same = (restore[:, 0, 0] + restore[:, 1, 1]) / 2
    switched = (restore[:, 1, 0] + restore[:, 0, 1]) / 2
    t = np.arange(5)[:, None] / 4
    total = t * same + (1 - t) * switched
    # One remaining error reverses the parity target. A tied vote always
    # earns half credit under either target.
    rate = total[..., None, None]
    response = rate * clean + (1 - rate) * (1 - clean)
    return {"total": total, "restore": restore, "response": response, "calls": calls}


def verify(x, z, y):
    mass = _histories()
    action = np.asarray(z["action"])
    upper = _audit(action, mass)
    result = _evaluate(action, mass, _clean(x))
    np.testing.assert_allclose(result["total"][:, :3], upper, atol=1e-12, rtol=0)
    _check({k: y[k] for k in result}, result)
    return result


def report():
    import rtm_repair_memoaux_data as src
    import rtm_repair_memoceiling_policy as p

    x = p.io.load(src.file(7644, "policy"), p.PINS[7644])
    z = p.io.load(p.file(7650, "policy"), p.PINS[7650])
    y = p.io.load(p.file(7651, "score"), p.PINS[7651])
    return {
        "run": 7652,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (7644, 7650, 7651)],
        "layout": "Check pointwise Bayes values and a rational dual bound under the L constraint. Integrate both audit histories, errors and first-check positions and recover all seventeen response rates.",
    }, verify(x, z, y)


if __name__ == "__main__":
    import rtm_repair_memoceiling_policy as p

    p.io.save(p.file(7652, "verify"), *report())
