"""Check online cadence, shared twin histories and exact integration."""

import unittest

import numpy as np
import rtm_age_stream as stream


class Stream(unittest.TestCase):
    def test_beta(self):
        np.testing.assert_allclose(
            stream.rates(np.zeros(128), 0), 1 / (2 + np.arange(128)), atol=1e-12, rtol=0
        )
        z = np.exp(np.random.default_rng(1147).normal(size=128))
        t, w = np.polynomial.legendre.leggauss(129)
        t = (1 + t) / 2
        w /= 2
        p = w.copy()
        for s, b in zip(stream.rates(z, 1 / 16), z, strict=True):
            self.assertAlmostEqual(s, p @ t, places=12)
            p *= 1 - t + t * b
            p = 15 * p / (16 * p.sum()) + w / 16

    def test_order(self):
        rng = np.random.default_rng(1147)
        z = np.exp(rng.normal(size=128))
        a = stream.rates(z, 1 / 16)
        for i in (0, 17, 63, 64, 120, 127):
            wrong = z.copy()
            wrong[i:] = 1
            np.testing.assert_array_equal(
                a[: i + 1], stream.rates(wrong, 1 / 16)[: i + 1]
            )
            wrong[i:] = z[i:]
            np.testing.assert_array_equal(a, stream.rates(wrong, 1 / 16))
        np.testing.assert_array_equal(
            stream.rates(z, 1 / 16, True)[64:], stream.rates(z[64:], 1 / 16)
        )
        np.testing.assert_allclose(stream.rates(z, 1), 0.5, rtol=0, atol=1e-14)

    def test_twins(self):
        z = np.linspace(0.1, 3, 192)
        for seed in (114800, 114801):
            a = stream.design(z, 0.4, seed)
            chosen = np.array(a["take"])
            np.testing.assert_array_equal(chosen[:64] // 2, np.arange(64))
            z2 = z.copy()
            z2[chosen[:64] ^ 1] = 100
            self.assertEqual(a, stream.design(z2, 0.4, seed))
            for name, layout in a["layouts"].items():
                self.assertEqual(sorted(layout["order"]), list(range(128)))
                if name != "shuffled":
                    self.assertEqual(layout["order"][0] // 64, seed % 2)
                v = stream.expand([layout["rates"]["forget"]] * 32)
                one = v.reshape(32, 192, 64)
                np.testing.assert_array_equal(one[:, :128:2], one[:, 1:128:2])
