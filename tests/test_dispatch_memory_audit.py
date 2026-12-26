"""Synthetic independent reference using rowwise softmax and primal normal equations."""

import unittest

import numpy as np
from rtm_dispatch_memory_audit import check


def _reference(records, context):
    def normalize(x, keep):
        x = x.astype(float)
        x -= np.average(x[:40], axis=0, weights=keep)
        return x / np.sqrt(np.sum(x * x, axis=1, keepdims=True))

    out = np.empty((2, 104))
    signs = np.tile([1.0, -1.0], 20)
    for i in range(104):
        keep = np.array([j // 2 != i // 2 for j in range(40)])

        x = normalize(records, keep)
        energy = 8 * (x[:40][keep] @ x[i])
        weights = np.exp(energy - energy.max())
        out[0, i] = (weights / weights.sum()) @ signs[keep]
        z = normalize(context, keep)
        contrast = (z[:40:2] - z[1:40:2])[keep[::2]]
        w = np.linalg.solve(
            contrast.T @ contrast + 0.25 * np.eye(z.shape[1]),
            2.0 * contrast.sum(axis=0),
        )
        out[1, i] = z[i] @ w
    return out


class DispatchMemoryAudit(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(6601)
        self.x = rng.normal(size=(104, 7))
        self.z = rng.normal(size=(104, 7))
        self.scores = _reference(self.x, self.z)

    def test_primal_narrow_and_wide_rank_deficient(self):
        for repeat in (1, 4):
            x = np.tile(self.x, (1, repeat)).astype(np.float32)
            z = np.tile(self.z, (1, repeat))
            actual = check(x, z, *_reference(x, z))
            self.assertIsInstance(actual, float)
            self.assertLess(actual, 1e-12)

    def test_held_pair_and_unseen_rows_cannot_train(self):
        x, z = self.x.copy(), self.z.copy()
        x[13] *= -50
        z[13] *= 50
        x[40:] += 4
        z[40:] -= 2
        new = _reference(x, z)
        np.testing.assert_array_equal(new[:, 12], self.scores[:, 12])
        self.assertFalse(np.array_equal(new[:, 2], self.scores[:, 2]))
        self.assertLess(check(x, z, *new), 1e-12)
        with self.assertRaises(ValueError):
            check(x, z, *self.scores)

    def test_tolerance_and_both_outputs(self):
        for col in range(2):
            for i in (0, 39, 40, 103):
                adjusted = self.scores.copy()
                adjusted[col, i] += 5e-11
                self.assertAlmostEqual(
                    check(self.x, self.z, *adjusted), 5e-11, delta=1e-13
                )
                adjusted[col, i] += 6e-11
                with self.assertRaises(ValueError):
                    check(self.x, self.z, *adjusted)

    def test_invalid_or_undefined_rows(self):
        e, r = self.scores
        for values in (
            (self.x[:103], self.z, e, r),
            (self.x, self.z[:, 1:], e, r),
            (self.x, self.z, e[:, None], r),
            (self.x, self.z, e, r.astype(np.float32)),
            (self.x, self.z, e, np.full(104, np.nan)),
            (self.x, np.full_like(self.z, np.inf), e, r),
            (np.ones_like(self.x), self.z, e, r),
            (self.x, np.zeros_like(self.z), e, r),
        ):
            with self.assertRaises(ValueError):
                check(*values)
        x = self.x.copy()
        x[-1] = x[:40].mean(axis=0)
        with self.assertRaisesRegex(ValueError, "Undefined"):
            check(x, self.z, e, r)
