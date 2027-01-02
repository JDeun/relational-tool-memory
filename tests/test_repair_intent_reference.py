"""Independent ticket-wise check of action and priority-report routing."""

import unittest

import numpy as np


def reference(on, off, gate, target, cond):
    """Return joint success, report accuracy, changed sign and lost credit by group."""
    on, off, gate, target, cond = map(np.asarray, (on, off, gate, target, cond))
    if on.ndim != 4 or on.shape[-1] != 4 or not all(on.shape):
        raise ValueError("Expected tickets, groups, draws and four sign variants")
    n, groups, draws, _ = on.shape
    if off.shape != (2, n) or gate.shape != off.shape or gate.dtype.kind != "b":
        raise ValueError("Expected action and report routes for every ticket")
    if target.shape != (n,) or not np.isin(target, (0, 1)).all():
        raise ValueError("Invalid ticket topic")
    if not all(np.isin(x, (-1, 0, 1)).all() for x in (on, off)):
        raise ValueError("Invalid decision sign")
    if (
        cond.shape != (groups, draws, 4, 2)
        or not np.isfinite(cond).all()
        or np.any(np.abs(cond) > 1 + 1e-12)
    ):
        raise ValueError("Invalid conditional direction")

    # Index by topic and decision sign + 1. A tied prediction splits its credit.
    credit = np.array([[0.0, 0.5, 1.0], [1.0, 0.5, 0.0]])
    result = np.zeros((groups, 4))
    for t, label in enumerate(target):
        topic = int(label)
        action, report = (
            on[t] if gate[mode, t] else np.full_like(on[t], off[mode, t])
            for mode in (0, 1)
        )
        # Under a positive source direction, checking the named topic is optimal.
        positive = (1.0 + cond[..., topic].astype(np.float64)) / 2
        match = credit[topic, action.astype(int) + 1]
        success = positive * (0.8275 * match + 0.4 * (1 - match))
        success += (1 - positive) * (0.4 * match + 0.8275 * (1 - match))
        baseline = credit[topic, int(off[1, t]) + 1]
        hit = credit[topic, report.astype(int) + 1]
        for column, values in enumerate(
            (success, hit, report != off[1, t], np.maximum(0, baseline - hit))
        ):
            result[:, column] += values.mean(axis=(1, 2))
    return result / n


class IntentReferenceTest(unittest.TestCase):
    def test_independent_routes_and_reversed_topic(self):
        on = np.ones((2, 2, 1, 4), dtype=np.int8)
        on[1, 0, 0] = [-1, 0, 1, 1]
        on[1, 1, 0] = -1
        off = np.array([[-1, -1], [1, -1]], dtype=np.int8)
        gate = np.array([[True, False], [False, True]])
        cond = np.ones((2, 1, 4, 2))
        cond[1] = -1
        np.testing.assert_allclose(
            reference(on, off, gate, [0, 1], cond),
            [[0.8275, 0.6875, 0.375, 0.3125], [0.4, 1, 0, 0]],
        )

    def test_losses_cannot_be_cancelled_by_gains(self):
        on = np.array([[[[1, -1, 0, 0], [-1, 1, 0, 0]]]], dtype=np.int8)
        cond = np.zeros((1, 2, 4, 2))
        cond[..., 0] = on[0] * 0.5
        cond[..., 1] = -1
        result = reference(on, [[1], [0]], [[True], [True]], [0], cond)
        np.testing.assert_allclose(result, [[0.61375 + 0.21375 / 4, 0.5, 0.5, 0.125]])

    def test_closed_gate_ignores_writes(self):
        on = np.ones((1, 1, 1, 4), dtype=np.int8)
        cond = np.ones((1, 1, 4, 2))
        for values in (on, -on):
            result = reference(values, [[0], [1]], [[False], [False]], [1], cond)
            np.testing.assert_allclose(result, [[0.61375, 0, 0, 0]])

    def test_bad_axes_and_values(self):
        args = [
            np.ones((1, 2, 3, 4), dtype=np.int8),
            [[1], [0]],
            [[True], [False]],
            [0],
            np.zeros((2, 3, 4, 2)),
        ]
        for i, bad in enumerate(
            (args[0] * 2, [1, 0], [[1], [0]], [2], args[4].swapaxes(0, 1))
        ):
            with self.subTest(i=i), self.assertRaises(ValueError):
                reference(*args[:i], bad, *args[i + 1 :])


if __name__ == "__main__":
    unittest.main()
