"""R1601. The negative controls conserve sensitivity inside each training block."""

import unittest

import numpy as np
import rtm_carry_permutation as trial


class Permutations(unittest.TestCase):
    def test_conserve(self):
        d = np.random.default_rng(72).uniform(-1, 1, (128, 16))
        d[0] = 0
        scales, index = trial.schedule(d)
        expected = np.broadcast_to(np.arange(16), index.shape)
        np.testing.assert_array_equal(np.sort(index, axis=-1), expected)
        np.testing.assert_array_equal(scales[0], d)
        np.testing.assert_array_equal(scales[1], 1)
        self.assertTrue(np.all(scales[2].std(-1) < 1e-14))
        self.assertTrue(np.all(scales[2:, 0] == 0))
        self.assertEqual(len({tuple(row.flatten()) for row in index}), 31)
        self.assertTrue((index != expected).any(-1).all())
        other = d.copy()
        other[127] *= -1
        np.testing.assert_array_equal(
            scales[:, :127], trial.schedule(other)[0][:, :127]
        )
