"""Independent enumeration of hidden signs, damaged observations and rechecks."""

import unittest

import numpy as np


def reference(on, off, gate, target, cond, inspect, error):
    """Return action success, lost report credit and both inspection rates per group."""
    on, off, gate, target, cond, inspect = map(
        np.asarray, (on, off, gate, target, cond, inspect)
    )
    if on.ndim != 4 or on.shape[-1] != 4 or not all(on.shape):
        raise ValueError("Expected tickets, groups, draws and four sign variants")
    n, groups, draws, _ = on.shape
    if off.shape != (2, n) or gate.shape != off.shape or gate.dtype.kind != "b":
        raise ValueError("Invalid action and report routes")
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
    if (
        inspect.shape != (*on.shape, 2)
        or not np.isfinite(inspect).all()
        or (inspect < 0).any()
        or (inspect.sum(-1, dtype=np.float64) > 1 + 1e-12).any()
    ):
        raise ValueError("Invalid recheck probabilities")
    if not np.isscalar(error) or not 0 <= error <= 1:
        raise ValueError("Invalid error probability")

    # Each score entry gives credit for signs -1, 0, +1, respectively.
    topic = target.astype(int)
    credit = np.array([[0.0, 0.5, 1.0], [1.0, 0.5, 0.0]])
    off_credit = credit[topic, off.astype(int) + 1][..., None, None]
    opened = gate[..., None, None]
    total = np.zeros((groups, 4))
    for k in range(4):
        actual = np.moveaxis(cond[:, :, k, :], -1, 0)[topic].astype(np.float64)
        positive = (1 + actual) / 2
        for xor, mass in ((0, 1 - error), (2, error / 2), (1, error / 2)):
            if not mass:
                continue
            observed = k ^ xor
            p = inspect[..., observed, :].astype(np.float64)
            checks = p[..., 0] + p[..., 1]
            for mode in (0, 1):
                total[:, 2 + mode] += mass / 4 * (opened[mode] * checks).mean((0, 2))
            # Include the no-check branch. Only a matching check undoes a flip.
            for selected, chance in ((0, 1 - checks), (2, p[..., 0]), (1, p[..., 1])):
                read = k if selected == xor else observed
                match = credit[topic[:, None, None], on[..., read].astype(int) + 1]
                action = np.where(opened[0], match, off_credit[0])
                report = np.where(opened[1], match, off_credit[1])
                good = positive * action + (1 - positive) * (1 - action)
                success = 0.8275 * good + 0.4 * (1 - good)
                loss = np.maximum(0, off_credit[1] - report)
                total[:, 0] += mass / 4 * (chance * success).mean((0, 2))
                total[:, 1] += mass / 4 * (chance * loss).mean((0, 2))
    return total


class RecheckReferenceTest(unittest.TestCase):
    def test_policy_reads_observed_signs_not_true_signs(self):
        on = np.array([[[[1, 1, -1, -1]]]], dtype=np.int8)
        cond = np.zeros((1, 1, 4, 2))
        cond[..., 0] = on[0]
        inspect = np.zeros((*on.shape, 2))
        inspect[..., :2, 0] = 1
        # The first sign is checked only when observed positive. Damage to
        # positive signs survives, damage to negative signs is corrected.
        result = reference(on, [[1], [1]], [[True], [True]], [0], cond, inspect, 1)
        np.testing.assert_allclose(result, [[0.720625, 0.75, 0.5, 0.5]])

    def test_fractional_rechecks_and_wrong_source(self):
        on = np.tile([-1, 1, -1, 1], (1, 2, 3, 1)).astype(np.int8)
        cond = np.zeros((2, 3, 4, 2))
        cond[..., 1] = -on[0]
        inspect = np.zeros((*on.shape, 2))
        inspect[:, 0] = [0.2, 0.35]
        inspect[:, 1] = [1, 0]
        result = reference(on, [[1], [0]], [[True], [True]], [1], cond, inspect, 0.4)
        # Only corruption of the second source matters here. A tied off report
        # loses a half point whenever the selected answer is wrong.
        np.testing.assert_allclose(
            result,
            [
                [0.8275 - 0.4275 * 0.2 * 0.65, 0.25, 0.55, 0.55],
                [0.8275 - 0.4275 * 0.2, 0.25, 1, 1],
            ],
        )

    def test_undamaged_still_pays_only_on_open_routes(self):
        on = np.zeros((2, 1, 1, 4), dtype=np.int8)
        cond = np.ones((1, 1, 4, 2))
        inspect = np.zeros((*on.shape, 2))
        inspect[0, ..., 0] = 1
        inspect[1, ..., 1] = 0.5
        result = reference(
            on,
            [[1, -1], [1, -1]],
            [[False, True], [True, False]],
            [0, 1],
            cond,
            inspect,
            0,
        )
        np.testing.assert_allclose(result, [[(0.8275 + 0.61375) / 2, 0.25, 0.25, 0.5]])

    def test_invalid_probabilities(self):
        on = np.zeros((1, 1, 1, 4), dtype=np.int8)
        cond = np.ones((1, 1, 4, 2))
        args = (on, [[1], [1]], [[True], [True]], [0], cond)
        for p, error in ((0.6, 0), (-0.1, 0), (np.nan, 1), (0, -1), (0, 1.1)):
            with self.subTest(p=p, error=error), self.assertRaises(ValueError):
                reference(*args, np.full((*on.shape, 2), p), error)


if __name__ == "__main__":
    unittest.main()
