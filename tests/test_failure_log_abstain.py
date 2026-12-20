import unittest
from math import comb

import numpy as np
import rtm_failure_log_abstain as m


class TestAbstention(unittest.TestCase):
    def test_sign(self):
        x = np.array(
            [[0, 1], [1, 0], [-1, 0], [0, 0], [-1, 1], [1, -1], [1, 1], [-1, -1]]
        )
        np.testing.assert_array_equal(m.agreement(x), [False] * 6 + [True, True])
        np.testing.assert_array_equal(m.agreement(x[:, ::-1]), m.agreement(x))

    def test_unbiased_choice_count(self):
        for k in range(9):
            keep = (np.arange(8) < k).reshape(4, 2)
            masks, i = m.equal_size(keep)
            self.assertEqual(len(masks), comb(8, k))
            np.testing.assert_array_equal(masks[i], keep)
            np.testing.assert_array_equal(masks.sum((1, 2)), k)
            np.testing.assert_allclose(masks.mean(0), k / 8, atol=1e-12, rtol=0)

    def test_probability_neutralization(self):
        with np.load(m.DEST.with_suffix(".npz")) as v:
            for name in ("qwen", "gemma"):
                options = v[name + "_prob"]
                masks = v[name + "_masks"]
                np.testing.assert_array_equal(
                    options[:-2], np.where(masks, options[-2], 0.5)
                )
                np.testing.assert_array_equal(options[-1], 0.5)
                self.assertAlmostEqual(
                    v[name + "_risk"][0, -1], v[name + "_risk"][1, -1]
                )
