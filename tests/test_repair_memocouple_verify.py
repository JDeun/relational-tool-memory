"""Synthetic exact-mass checks for the coupled source audit."""

import unittest

import numpy as np
import rtm_repair_memocouple_verify as verifier


def _votes():
    votes = np.empty((3, 32, 2, 2, 2, 2, 2, 2, 2, 3), dtype=np.int8)
    for world, a, b in np.ndindex(2, 2, 2):
        past = 1 - 2 * (world ^ a)
        check = 1 - 2 * (world ^ b)
        votes[..., world, a, b, :] = [(past + check) // 2, past, check]
    return votes


class CoupledTransfer(unittest.TestCase):
    def test_audit_extremes(self):
        # Perfectly coupled equal errors never disagree. One uncoupled tool
        # changes the count difference by exactly one with equal signs.
        prob = verifier._allocation(10, 10) / 20**4
        np.testing.assert_array_equal(prob[15], [[1, 0, 0], [1, 0, 0]])
        np.testing.assert_array_equal(prob[14], [[1, 0, 0], [0, 0.5, 0.5]])
        np.testing.assert_array_equal(prob[0, 0], [6 / 16, 5 / 16, 5 / 16])
        np.testing.assert_array_equal(prob[0, 1], prob[0, 0])
        # A flawless past source prevents choosing the check alone.
        np.testing.assert_array_equal(verifier._allocation(0, 7)[..., 2], 0)

    def test_distinct_fold_vertices(self):
        # A common vertex cancels the two contributions, while separate
        # vertices can retain one without the other.
        gains = np.zeros((3, 2, 5, 8, 16, 2), dtype=np.int64)
        gains[:, :, 0, 1, 5] = 7
        gains[:, :, 0, 2, 5] = -7
        shared, free = verifier._limits(gains)
        np.testing.assert_array_equal(shared, 0)
        np.testing.assert_array_equal(free[..., 0], -7)
        np.testing.assert_array_equal(free[..., 1], 7)

    def test_source_reversal_and_cancellation(self):
        votes = _votes()
        votes[1] = 0
        r = verifier.recount(votes)
        np.testing.assert_allclose(r["fixed"][0], 0.81)
        np.testing.assert_allclose(r["fixed"][1], 0.5)
        np.testing.assert_array_equal(r["gain"][:, 0], -r["gain"][:, 1])
        np.testing.assert_array_equal(r["gain"][:, :, 2], 0)
        np.testing.assert_array_equal(r["bounds"], r["freeBounds"])
        np.testing.assert_array_equal(r["valid"], [True, False, True])
        np.testing.assert_array_equal(r["negative"], [True, False, True])
        # At vertex 15, selecting check in the first environment is impossible.
        expected = 0.15 * (1 - 0.7**4 - 4 * 0.3 * 0.7**3)
        self.assertAlmostEqual(r["gain"][0, 0, 0, 15, 0], expected)

    def test_hidden_world_and_derived_tampering(self):
        votes = _votes()
        s = verifier.recount(votes)
        z = {"allocation": s.pop("allocation"), "votes": votes.copy()}
        verifier.verify(votes, z, s)
        s["freeBounds"][1, 1, 0, 1] += 1e-6
        with self.assertRaises(AssertionError):
            verifier.verify(votes, z, s)
        votes.flat[0] *= -1
        with self.assertRaises(ValueError):
            verifier.recount(votes)
