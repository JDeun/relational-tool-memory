import unittest

import numpy as np
import rtm_repair_twosided_policy as p


class Play(unittest.TestCase):
    def test_tie_and_domination(self):
        d = np.zeros((1, 2, 5, 82), dtype=np.int64)
        d[0, 1, 3] = 1
        d[0, 1, 3, 1:] = 2
        c, m = p.play(d, np.full((1, 2), 1 / 256))
        self.assertEqual((c[0, 0, 0], c[0, 1, 3], m[0]), (4096, 4096, 4097))
        np.testing.assert_array_equal(c.sum(-1), 4096)
        self.assertEqual(m.sum(), 4178)

    def test_cancellation_within_slot(self):
        index = np.array(list(np.ndindex(8, 2, 8)))
        index[:, 2] %= 2
        raw = np.zeros((13, 128, 83), dtype=np.int8)
        raw[1, :, 0] = 1
        act = np.tile(np.arange(5), (4, 1))
        args = (
            index,
            np.zeros((17, 4, 2, 2, 2, 16), int),
            raw,
            np.full((5, 5, 17), 1 / 17),
            act,
        )
        x, w = p.payoff(*args, True)
        self.assertFalse(x.any())
        x, w = p.payoff(*args, False)
        self.assertTrue(x.any())
        self.assertAlmostEqual(w.sum(), 0.5)
        with self.assertRaises(ValueError):
            p.play(x, w * 0 - 1)
