"""R8039. Synthetic exact counts against two concrete demonstrations."""

import unittest

import numpy as np
import rtm_repair_memolane_score as original
import rtm_repair_memolaneblank_score as scoring
from test_repair_memolane_score import synthetic


def reference(counts):
    checks = np.ones((2, 32, 2, 3, 3), dtype=bool)
    checks[..., 2] = np.arange(32)[None, :, None, None] < counts[:, None]
    return {"checks": checks}


class PlaceholderScoring(unittest.TestCase):
    def test_signed_changes_and_pass(self):
        d, y = synthetic()
        y["contrast"][0, :12, 1, 2] = 0.01
        first = np.array([[[1, 3, 28], [2, 5, 20]], [[3, 6, 15], [4, 1, 25]]])
        second = np.array([[[2, 1, 19], [1, 4, 28]], [[2, 7, 17], [6, 2, 24]]])
        z = scoring.score(d, y, reference(first), reference(second))
        for key, value in original.score(d, y).items():
            np.testing.assert_array_equal(z[key], value)
        self.assertEqual(z["delta"].shape, (2, 2, 3, 2))
        self.assertEqual(z["delta"].dtype.kind, "i")
        for idx, prior in enumerate((first, second)):
            np.testing.assert_array_equal(z["delta"][..., idx], [0, 0, 32] - prior)
        np.testing.assert_array_equal(z["maxPrior"], np.maximum(first, second))
        np.testing.assert_array_equal(z["improve"], [True, False])

    def test_both_tasks_and_both_examples(self):
        counts = np.full((2, 2, 3), 16)
        z = {**reference(counts), "pass": np.ones(2, dtype=bool)}
        prior = np.full_like(counts, 17)
        prior[..., 2] = 12
        equal = scoring._compare(z, reference(prior), reference(prior))
        np.testing.assert_array_equal(equal["improve"], [True, True])
        for example, task in np.ndindex(2, 2):
            old = [prior.copy(), prior.copy()]
            old[example][0, task, 2] += 1
            row = scoring._compare(z, reference(old[0]), reference(old[1]))
            np.testing.assert_array_equal(row["improve"], [False, True])

    def test_invalid_prior(self):
        for bad in (np.ones((2, 32, 2, 3, 3)), np.ones((2, 32, 2, 3), bool)):
            with self.assertRaises(ValueError):
                scoring._counts({"checks": bad})
