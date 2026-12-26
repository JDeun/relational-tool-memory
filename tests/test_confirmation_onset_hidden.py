import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_onset_hidden as m


class OnsetMemory(unittest.TestCase):
    def test_no_alias(self):
        old = np.zeros((5, 2, 2, 8))
        old[:, :, :, 0] = np.array([0.5, 0.75])[:, None]
        ix = np.array([1, 1, 0, 1, 1])
        y = np.array([[0.1, 0, 0], [0, 0.1, 0], [0.1, 0, 0], [0.1, 0, 0], [0, 0, 0.1]])
        before = old.copy()
        k, prior, updated = m.compress(ix, old, y)
        self.assertEqual(len(prior), 4)
        np.testing.assert_array_equal(prior[k], ix)
        np.testing.assert_array_equal(old, before)
        out = m.rotate(updated).numpy()[:, k]
        for i, r in enumerate((0, 1, -1)):
            np.testing.assert_array_equal(out[i, :, 0, 4:7], np.roll(y, r, axis=-1))
            np.testing.assert_array_equal(out[i, :, 1], old[0, ix, 1])

    def test_reject(self):
        with self.assertRaises(ValueError):
            m.revise(np.zeros((2, 8)), np.array([0.1, 0.5, 0.6]))
