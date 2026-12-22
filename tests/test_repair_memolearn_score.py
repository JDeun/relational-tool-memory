import unittest

import numpy as np
import rtm_repair_memolearn_score as s


def synthetic():
    return {
        "votes": np.zeros((2, 32, 2, 2, 13), dtype=np.int8),
        "passed": np.array([True, True]),
        "control": np.arange(5),
        "threshold": np.array([0.05, 0.01, 0.01, 0.01, 0.01]),
    }


class MemoLearnScore(unittest.TestCase):
    def test_perfect_primary_tied_controls_and_failed_backbone(self):
        z = synthetic()
        z["votes"][..., 5] = [1, -1]
        z["passed"][1] = False
        y = s.evaluate(z)
        np.testing.assert_array_equal(y["clusterHolm"], 10 / 2**29)
        np.testing.assert_allclose(y["clusterOmitMin"], 0.5)
        self.assertEqual(y["score"].shape, (2, 32, 13))
        self.assertEqual(y["diff"].shape, (2, 32, 5))
        np.testing.assert_array_equal(y["score"][..., 5], 8)
        np.testing.assert_array_equal(y["score"][..., :5], 4)
        np.testing.assert_array_equal(y["lang"][..., 5], 1)
        np.testing.assert_array_equal(y["domains"][..., :5], 0.5)
        np.testing.assert_array_equal(y["diff"], 4)
        np.testing.assert_array_equal(y["omitted"], 0.5)
        np.testing.assert_array_equal(y["exceed"], 1)
        np.testing.assert_array_equal(y["adjusted"], 10 / 2**32)
        np.testing.assert_array_equal(y["valid"], [[True] * 5, [False] * 5])

    def test_one_language_tie_rejects_every_comparison(self):
        z = synthetic()
        # Each model wins only in a different language, against all controls.
        z["votes"][0, :, 0, :, 5] = [1, -1]
        z["votes"][1, :, 1, :, 5] = [1, -1]
        y = s.evaluate(z)
        np.testing.assert_array_equal(y["lang"][..., 5], [[1, 0.5], [0.5, 1]])
        self.assertTrue((y["adjusted"] < 0.05).all())
        self.assertTrue((y["omitted"] > 0).all())
        self.assertFalse(y["valid"].any())

    def test_holm_counts_pairs_once_across_both_models(self):
        for n in (7, 8):
            z = synthetic()
            z["votes"][:, :n, :, :, 5] = [1, -1]
            y = s.evaluate(z)
            np.testing.assert_array_equal(y["exceed"], 2 ** (32 - n))
            np.testing.assert_array_equal(y["adjusted"], 10 / 2**n)
            np.testing.assert_array_equal(y["valid"], n == 8)
            np.testing.assert_array_equal(y["domains"][:, 0, 5], 0.5 + n / 32)
            np.testing.assert_array_equal(y["domains"][:, 1, 5], 0.5)
            np.testing.assert_array_equal(y["omitted"][:, 0], (n - 1) / 62)
            np.testing.assert_array_equal(y["omitted"][:, -1], n / 62)

    def test_neutral_requires_five_points(self):
        z = synthetic()
        # Ten half-points from ten independent pairs is 10/256 of full credit.
        for i in range(10):
            z["votes"][:, i, i % 2, 0, 5] = 1
        y = s.evaluate(z)
        np.testing.assert_array_equal(y["valid"], [[False, True, True, True, True]] * 2)

    def test_reject_changed_design(self):
        for key, replacement in (
            ("votes", np.full((2, 32, 2, 2, 13), 2, dtype=np.int8)),
            ("passed", np.ones(2)),
            ("threshold", np.full(5, 0.01)),
            ("control", [0, 1, 2, 3, 6]),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                s.evaluate({**synthetic(), key: replacement})
