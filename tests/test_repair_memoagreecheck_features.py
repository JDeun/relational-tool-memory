import unittest

import numpy as np
from rtm_repair_memoagreecheck_features import pick
from rtm_repair_memodispute_direct import direct
from rtm_repair_memodispute_features import beliefs
from rtm_repair_memofollow_features import basis
from test_repair_memodispute_features import panel


class Compatible(unittest.TestCase):
    def test_choice(self):
        b, t = panel()
        for x in (np.zeros((256, 3)), np.random.default_rng(6).normal(size=(256, 12))):
            h = beliefs(x, b, t)
            ix, c = pick(x, b, t, h["choice"])
            m = direct(x, b, t, h["choice"], h["coeff"])
            np.testing.assert_equal(
                np.einsum("ijk,ilk->ilj", basis(b)[128:], c), m[..., 1]
            )
            self.assertTrue(((h["nearest"][:, None] == c).all(2)).any(1).all())
            for i, j in np.ndindex(128, 2):
                self.assertEqual(t[ix[i, j], h["choice"][i]], j)
            with self.assertRaises(ValueError):
                pick(x, b, t, np.full(128, 8))
