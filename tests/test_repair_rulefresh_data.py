import unittest

import numpy as np
from rtm_repair_rulefresh_data import challenge


class Panel(unittest.TestCase):
    def test_assignments_and_history(self):
        old = {
            "example": np.array(["old"]),
            "historyExample": np.array(["history"]),
            "beta": np.arange(20),
            "general": np.arange(24),
        }
        result = challenge(old)
        np.testing.assert_array_equal(result["beta"], old["beta"])
        idx = result["index"]
        np.testing.assert_array_equal(
            np.unique(idx, axis=0, return_counts=True)[1], np.full(32, 4)
        )
        np.testing.assert_array_equal(
            np.sort(result["order"], axis=1),
            4 * (2 * idx[:, 0] + idx[:, 1])[:, None] + np.arange(4),
        )
        self.assertEqual(result["gram"].shape, (16, 4, 4, 4))
        self.assertEqual(result["cross"].shape, (128, 4, 4))
        with self.assertRaisesRegex(ValueError, "Repeated"):
            challenge(result)

        mask = result["mass"][0].any((1, 2))
        for name in ["soft", "placebo"]:
            np.testing.assert_array_equal(
                result[name][:, mask], result["score"][0][:, mask]
            )
            self.assertTrue((abs(result[name]) <= 1).all())

    def test_tie_and_partial(self):
        from rtm_repair_rulefresh_data import partial_evidence

        queries = np.array([["11 22 33|44 55 66|77 88 99", "011 044 099"]] * 2)
        pairs = np.array([[0, 6], [6, 0]])
        exact = np.zeros((2, 4, 2), int)
        exact[0, 0] = 1
        extra = partial_evidence(pairs, np.array([[1, 1], [-1, -1]]), queries, exact)
        np.testing.assert_array_equal(extra[:, 0], np.stack([exact[0]] * 2))
        np.testing.assert_array_equal(extra[0, 1, 3], [3, 1])
        self.assertFalse(extra[1, 1].any())
