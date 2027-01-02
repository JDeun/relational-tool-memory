"""Synthetic audit transfers, corrupted paths, and held-out groups for R7496."""

import unittest

import numpy as np
import rtm_repair_memoprior_verify as verifier


def _example():
    phi = np.broadcast_to(np.eye(2), (32, 3, 2, 2)).copy()
    paths = np.zeros((2, 32, 2, 2, 2, 2, 2, 16), dtype=np.int8)
    for path in (0, 9, 15):
        paths[..., path] = [1, -1]
    paths[..., 14] = [-1, 1]
    return {"testPhi": phi}, {"paths": paths}


class AuditTransfer(unittest.TestCase):
    def test_enumerated_weights(self):
        # With a perfect past source and four fair check flags, exactly one
        # pattern has zero errors and four have precisely one.
        prob = verifier._audit(0, 10, False) / 20**8
        np.testing.assert_array_equal(prob[0], [5 / 16, 11 / 16, 0])
        np.testing.assert_array_equal(prob[1], [1 / 16, 15 / 16, 0])
        np.testing.assert_array_equal(prob[-1], [0, 1, 0])
        np.testing.assert_array_equal(verifier._audit(0, 10, True)[-1], [0, 0, 20**8])
        np.testing.assert_array_equal(verifier._audit(4, 4, True)[-1], [20**8, 0, 0])

    def test_world_and_record_bits(self):
        d, y = _example()
        votes = verifier.decisions(d, y)
        np.testing.assert_array_equal(votes[0], votes[2])
        np.testing.assert_array_equal(votes[0, 0, 0, 0, 0, 0, 0, 0, 1], [0, 1, -1])
        np.testing.assert_array_equal(votes[2, 0, 0, 0, 0, 0, 1, 1, 0], [0, 1, -1])
        y["paths"][0, ..., 8] = 1
        y["paths"][0, ..., 13] = -1
        votes = verifier.decisions(d, y)
        np.testing.assert_array_equal(votes[0, ..., 1, 0, 0], 1)
        np.testing.assert_array_equal(votes[0, ..., 0, 1, 0], -1)

    def test_stable_reversal_and_verification(self):
        d, y = _example()
        votes = verifier.decisions(d, y)
        z = {"votes": votes}
        r = verifier.recount(votes)
        result = verifier.verify(d, y, z, r)
        mean = result["expected"]
        np.testing.assert_allclose(mean[0, 0, 0, 2:], [0.8, 0.95, 0.65, 0.95])
        np.testing.assert_allclose(mean[2, 1, 0, 2:], [0.8, 0.65, 0.95, 0.95])
        np.testing.assert_allclose(mean[:, :, 2], 0.8)
        self.assertGreater(mean[0, 0, 0, 0], 0.8)
        self.assertLess(mean[0, 1, 0, 0], 0.8)
        r["folds"][0, 0, 0, 0, 0] += 1e-6
        with self.assertRaises(AssertionError):
            verifier.verify(d, y, z, r)
        votes.flat[0] = -1
        with self.assertRaises(AssertionError):
            verifier.verify(d, y, z, r)

    def test_only_function_and_unchecked_items(self):
        votes = np.zeros((3, 32, 2, 2, 2, 2, 2, 2, 2, 3), np.int8)
        for world in (0, 1):
            votes[:, 3::8, ..., world, :, :, :] = 1 - 2 * world
            for alias in (0, 1):
                votes[:, :, :, alias, 1 - alias, :, world] = 2 * world - 1
        result = verifier.recount(votes)
        np.testing.assert_allclose(result["folds"][..., 3], 0.5)
        np.testing.assert_allclose(result["folds"][..., 2], 16 / 28)
        np.testing.assert_allclose(result["expected"], 18 / 32)
        np.testing.assert_array_equal(result["switch"], -1)
        np.testing.assert_array_equal(result["switchStrong"], -1)
        np.testing.assert_array_equal(result["valid"], False)

    def test_summary_and_derived_tampering(self):
        d, y = _example()
        votes = verifier.decisions(d, y)
        result = verifier.recount(votes)
        np.testing.assert_allclose(result["means"][..., 2:5], 0.81)
        np.testing.assert_allclose(result["selection"].sum(-1), 1.0)
        np.testing.assert_allclose(result["switch"], 0.5)
        np.testing.assert_allclose(result["switchStrong"], 0.5)
        np.testing.assert_allclose(result["worst"], result["strong"][:, 1])
        np.testing.assert_allclose(result["omitMin"], result["transferGain"][:, 0])
        np.testing.assert_array_equal(result["prediction"], True)
        np.testing.assert_array_equal(result["valid"], True)
        for key in ("valid", "prediction", "switch", "selection"):
            changed = result[key].copy()
            changed.flat[0] = 0 if changed.flat[0] else 1
            with self.subTest(key=key), self.assertRaises(AssertionError):
                verifier.verify(d, y, {"votes": votes}, {**result, key: changed})

    def test_boundaries_and_strict_gates(self):
        gains = np.array([[0, 4], [-2, 0], [-2, 6], [3, 3], [0, 0], [3, 2]])
        np.testing.assert_array_equal(
            verifier._switch(gains, 1), [0, 1, 0.25, -1, -1, -1]
        )
        unit = 28 * 16 * 2 * 20**10
        totals = np.full((3, 2, 5, 6, 8), unit // 2, dtype=np.int64)
        totals[:, 0, :, 0] += unit // 100
        totals[:, 1, :, 0] -= unit // 100
        totals[1, 0, :, 3] = totals[1, 0, :, 0]
        totals[2, 0, :, 0, 0] -= unit // 100
        totals[2, 0, :, 0, 1] += unit // 100
        summary = verifier._summary(totals)
        np.testing.assert_array_equal(summary["prediction"], True)
        np.testing.assert_array_equal(summary["valid"], [True, False, False])
