import unittest

import numpy as np
from switch_episodes import KS, assemble, choose


class EpisodeTest(unittest.TestCase):
    def test_crossed(self):
        rng = np.random.default_rng(490301002)
        r = rng.integers(-4, 150, (8, 2, 2, 4))
        old = rng.integers(2, size=(8, 2))
        q = np.stack((np.arange(8) % 4, 4 + np.arange(8) % 4), axis=1)
        x, t, y = assemble(r, old, q)
        for i in range(8):
            for s in range(4):
                for j in (0, 1):
                    p = (s >> (1 - j)) & 1
                    a = r[i, j, p]
                    self.assertEqual(
                        x[i, s, j].tolist(), [r[i, j, old[i, j], 0], a[1], a[2]]
                    )
                    self.assertEqual(y[i, s, j], a[-1])
                    self.assertEqual(t[i, s, j], a[-1] * KS[q[i, j] % 4] > 1024)
        r[:, :, :, 3] = 0
        np.testing.assert_array_equal(x, assemble(r, old, q)[0])

    def test_donor(self):
        i, s, alt, d = choose(80)
        self.assertTrue(np.all(i != d))
        for j in (0, 1):
            np.testing.assert_array_equal(s ^ alt[:, j], np.full(len(s), 2 - j))
