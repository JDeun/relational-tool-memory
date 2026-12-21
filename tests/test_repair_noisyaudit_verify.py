import unittest

import numpy as np
import rtm_repair_noisyaudit_verify as v


class Budget(unittest.TestCase):
    def test_no_double_booking(self):
        idx = np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0)
        masks = np.zeros((4, 2, 2, 8, 128), bool)
        masks[:, :, :, 1, ::8] = True
        c = np.zeros((4, 16), int)
        live, past = v.check_budget(idx, c, masks)
        self.assertEqual(live.sum(), 256)
        self.assertEqual(past.sum(), 6 * 256)
        masks[1, 1, 1, 5, 0] = True
        with self.assertRaises(ValueError):
            v.check_budget(idx, c, masks)

    def test_independent_tally(self):
        rng = np.random.default_rng(7125)
        idx = rng.permutation(np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0))
        d = rng.integers(-1, 2, (2, 4, 2, 2, 8, 18, 128), dtype=np.int8)
        state = rng.integers(0, 9, (4, 2, 2, 8, 16))
        ok = np.array([True, False])
        expected = v.totals(d, state, idx, ok)
        actual = v.score.evaluate(d, state, idx, v.p.old.MIX, v.p.NOISE, ok)
        for k, x in expected.items():
            np.testing.assert_array_equal(x, actual[k])
