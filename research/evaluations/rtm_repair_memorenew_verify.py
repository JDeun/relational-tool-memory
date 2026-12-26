"""R7592. Independent enumeration of two early and two recent checks per source."""

from itertools import product
from math import prod

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memorepeat_verify import _RATES

_COUNTS = (3,) * 4
_MASS = len(_RATES) * 20**10


def _joint():
    """Probability numerators for check counts and both future error flags."""
    joint = np.zeros((*_COUNTS, 2, 2, 2), dtype=np.int64)
    for first, last in _RATES:
        for change, (p, q) in enumerate(((first, last), (last, first))):
            rates = (first, last, first, last, p, q, p, q, p, q)
            for bits in product((0, 1), repeat=10):
                key = tuple(bits[i] + bits[i + 2] for i in (0, 1, 4, 5))
                amount = prod(
                    r if b else 20 - r for b, r in zip(bits, rates, strict=True)
                )
                joint[(*key, change, bits[8], bits[9])] += amount
    if not (joint.sum((0, 1, 2, 3, 5, 6)) == _MASS).all():
        raise ArithmeticError("Incomplete error law")
    return joint


def _plan(joint):
    # Condition on an exactly-one-error event only for the relative odds.
    # Usage is matched under the unconditional audit law.
    prior = 3 * joint[..., 0, :, :] + joint[..., 1, :, :]
    a = prior[..., 0, 1]
    b = prior[..., 1, 0]
    nonzero = a != b
    use = 4 * abs(a - b) >= a + b
    mass = prior.sum((-1, -2))
    matched = mass[use].sum() / mass[nonzero].sum()
    belief = (a - b) / (a + b)
    active = np.where(use, np.where(a > b, 1, 2), 0)
    always = np.where(nonzero, np.where(a > b, 1, 2), 0)
    first, last, recent_first, recent_last = np.indices(_COUNTS)

    def prefer(difference):
        return np.where(difference > 0, 1, np.where(difference < 0, 2, 0))

    old = last - first
    recent = recent_last - recent_first
    # Columns 1 and 2 initially use every nonzero sign. Thin column 1
    # analytically after integration, mixing with the hidden prediction.
    marks = np.stack(
        [
            active,
            always,
            always,
            prefer(old),
            prefer(recent),
            prefer(old + recent),
            np.zeros_like(active),
            active,
            active,
            active,
            active,
        ],
        -1,
    )
    return belief, np.asarray(matched), marks


def _integrate(x, joint, marks, matched):
    v = np.asarray(x["paths"])
    groups = np.asarray(x["groups"])
    if (
        v.shape != (2, 32, 8, 2, 2, 3, 8)
        or v.dtype.kind != "i"
        or not np.isin(v, (-1, 0, 1)).all()
        or not np.array_equal(groups, np.arange(8)[:, None] + 8 * np.arange(4))
        or not np.array_equal(x["rates"], np.asarray(_RATES) / 20)
    ):
        raise ValueError("Changed choices, audit groups or rate pairs")
    # Accumulate signed margins before weighting histories. Each fold removes
    # the four operators whose two records were checked.
    pooled = np.zeros((2, 2, 2, 3, 8), dtype=np.int64)
    for group in groups:
        pooled += np.delete(v, group, axis=1).sum((1, 2))
    rows = 8 * 28 * 8
    methods = np.array([0] * 7 + [1, 2, 3, 7])
    total = np.zeros((2, 2, 11), dtype=np.int64)
    single = np.zeros_like(total)
    for left, right in np.ndindex(2, 2):
        # At fixed error flags, pool both equally likely true rules and
        # give one half-point on a tie. The sign index varies by history.
        credit = 2 * rows + pooled[:, left, right] - pooled[:, 1 - left, 1 - right]
        by_history = credit[:, marks, methods]
        weighted = np.einsum("mabcdk,abcds->msk", by_history, joint[..., left, right])
        total += weighted
        if left != right:
            single += weighted
    sole = (joint[..., 0, 1] + joint[..., 1, 0]).sum((0, 1, 2, 3))
    np.testing.assert_array_equal(sole, _MASS // 100 * 33)

    def normalize(count, unit):
        out = count / (4 * rows * unit)
        out[..., 1] = matched * out[..., 2] + (1 - matched) * out[..., 6]
        return out

    return normalize(total, _MASS), normalize(single, int(sole[0]))


def rebuild(x):
    joint = _joint()
    belief, matched, marks = _plan(joint)
    expected, conflict = _integrate(x, joint, marks, matched)
    return {"belief": belief, "matched": matched}, {
        "expected": expected,
        "conflict": conflict,
        "mix": (3 * expected[:, 0] + expected[:, 1]) / 4,
    }


def verify(x, z, y):
    policy, result = rebuild(x)
    _check({k: z[k] for k in policy}, policy)
    _check({k: y[k] for k in result}, result)
    return dict(policy, **result)


def report():
    import rtm_repair_memorenew_policy as p
    import rtm_repair_memosigned_policy as old

    x = p.io.load(old.DEST, p.PINS[7584])
    z = p.io.load(p.DEST, p.PINS[7590])
    y = p.io.load(p.file(7591, "score"), p.PINS[7591])
    return {
        "run": 7592,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (7584, 7590, 7591)],
        "layout": "Enumerate ten error flags, recover conditional beliefs and unconditional usage, then check held-out expected accuracy and single-error accuracy under both shifts.",
    }, verify(x, z, y)


if __name__ == "__main__":
    import rtm_repair_memorenew_policy as p

    p.io.save(p.file(7592, "verify"), *report())
