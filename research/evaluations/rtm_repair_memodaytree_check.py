"""Independent integer audit of public, two-step delivery question trees."""

from itertools import product

import numpy as np


def _codes(values, shape, low, high):
    x = np.asarray(values)
    if (
        x.shape != shape
        or x.dtype.kind not in "iu"
        or (x < low).any()
        or (x > high).any()
    ):
        raise ValueError(
            f"Expected integer codes {low} through {high} of shape {shape}"
        )
    return x.astype(np.int64, copy=False)


def _hypotheses(a, h):
    """Enumerate equally likely retention bits and weighted supplier pairs."""
    n = len(h)
    days = np.empty((n, 32, 8), dtype=np.int64)
    weights = np.empty((n, 32), dtype=np.int64)
    for k, (old, now, keep) in enumerate(product(range(4), range(4), (False, True))):
        match = h == a[:, old]
        # A matching day is nine times as likely as each specific exception.
        # Keeping the supplier is three times as likely as any one switch.
        weights[:, k] = 9 ** match.sum(1) * (3 if old == now else 1)
        days[:, k] = np.where(keep & ~match, h, a[:, now])
    return days, weights


def _enumerate(a, h, item, predictions):
    n = len(h)
    days, weights = _hypotheses(a, h)
    total = weights.sum(1)
    votes = np.eye(4, dtype=np.int64)[days[:, :, 4:]] * weights[:, :, None, None]
    rows = np.arange(n)
    best = np.empty((n, 4, 4, 4, 4), dtype=np.int64)
    greedy = np.empty((n, 4), dtype=np.int64)
    # Policy, first probe, first day, second probe. A repeated probe is
    # ineligible even when every available leaf has zero mass.
    gain = np.full((n, 5, 4, 4, 4), -1, dtype=np.int64)
    for i, j in product(range(4), repeat=2):
        # Bin all four delivery targets jointly for this ordered probe pair.
        # If i == j the only reachable cells lie on the receipt diagonal.
        table = np.zeros((n, 4, 4, 4, 4), dtype=np.int64)
        np.add.at(table, (rows[:, None], days[:, :, i], days[:, :, j]), votes)
        target = table[rows, :, :, item - 4, :]
        best[:, i, :, j] = target.argmax(-1)
        if i == j:
            # A repeated question yields precisely the one-receipt forecast.
            greedy[:, i] = table.max(-1).sum((1, 2, 3))
            continue
        gain[:, 0, i, :, j] = table.max(-1).sum((2, 3))
        gain[:, 1, i, :, j] = target.max(-1).sum(2)
        picked = np.take_along_axis(target, predictions[:, i, :, j], axis=-1)
        gain[:, 2:, i, :, j] = picked.sum(2).transpose(0, 2, 1)

    # Select first after maximizing each conditional second question, except
    # for the public greedy plan whose first decision sees no second step.
    first = gain.max(-1).sum(-1).argmax(-1)
    first[:, 0] = greedy.argmax(-1)
    policies = np.arange(5)
    second = gain[rows[:, None], policies, first].argmax(-1)
    # Evaluate even the four-target public plan on the requested item alone.
    readers = np.array([1, 1, 2, 3, 4])
    selected = gain[rows[:, None], readers, first]
    successes = np.take_along_axis(selected, second[..., None], axis=3).sum((2, 3))
    if (successes > successes[:, 1:2]).any():
        raise AssertionError("A plan exceeded the two-question Bayes bound")
    return {
        "first": first,
        "second": second,
        "best": best,
        "value": successes / total[:, None],
        "total": total,
    }


def verify(a, h, item, predictions, plan):
    """Verify every day code and decision using only public inputs and forecasts."""
    n = len(a)
    if not n:
        raise ValueError("Empty public panel")
    a = _codes(a, (n, 4, 8), 0, 3)
    h = _codes(h, (n, 8), 0, 3)
    item = _codes(item, (n,), 4, 7)
    predictions = _codes(predictions, (n, 4, 4, 4, 4, 3), 0, 3)
    expected = _enumerate(a, h, item, predictions)
    for key, result in expected.items():
        saved = np.asarray(plan[key])
        if saved.shape != result.shape:
            raise AssertionError(f"Unexpected dimensions for {key}")
        if key == "value":
            if saved.dtype.kind != "f":
                raise TypeError("Expected floating-point plan values")
            np.testing.assert_allclose(
                saved, result, atol=1e-12, rtol=0, equal_nan=False
            )
        else:
            if saved.dtype.kind not in "iu":
                raise TypeError(f"Expected integer {key}")
            np.testing.assert_array_equal(saved, result, err_msg=key)
    return True
