import unittest

import numpy as np
from rtm_repair_memodispute_features import beliefs


def panel():
    ix = np.arange(8)
    bits = np.tile(
        np.stack((ix * 0, (ix >> 1) % 2, ix * 0, ix % 2, ix // 4), 1), (256, 1, 1)
    )
    a, b, q = bits[0][:, [1, 3, 4]].T
    y = np.array([q, 1 - q, a, 1 - a, b, 1 - b, 1 ^ (a ^ b), a ^ b])
    return bits, np.tile(y, (16, 1))


class Check(unittest.TestCase):
    def test_flat(self):
        b, t = panel()
        x = beliefs(np.zeros((256, 1)), b, t)
        np.testing.assert_equal(x["choice"], np.zeros(128))
        np.testing.assert_equal(x["coeff"][:, 0], np.zeros((128, 4)))
        np.testing.assert_equal(x["coeff"][:, 1], -x["coeff"][:, 2])

    def test_replay(self):
        from rtm_repair_memodispute_replay import replay

        b, t = panel()
        emb = np.random.default_rng(54).normal(size=(256, 17))
        x = beliefs(emb, b, t)
        other = replay(emb, b, t)
        for k in x:
            np.testing.assert_allclose(x[k], other[k], atol=1e-12, rtol=0)
        t[0, 2] ^= 1
        with self.assertRaises(ValueError):
            beliefs(emb, b, t)
