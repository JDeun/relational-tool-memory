import unittest

import numpy as np
import rtm_repair_memodaydory_copperplover as x


class Reset(unittest.TestCase):
    def test_reset(self):
        c = x.start(x.EMPTY)
        like = np.arange(1, 36)[None, :]
        a, reset = x.step(c, like, np.array([1.0, 2.0, -0.2]), 0.1, 0.12)
        self.assertTrue(reset)
        np.testing.assert_allclose(a[2], x.EMPTY)
        np.testing.assert_allclose(a[3], [1.0, 2.0, 0.0])
        self.assertEqual(a[4], 0.0)

    def test_semigroup(self):
        like = np.arange(1, 36)[None, :]
        c = x.start(x.EMPTY)
        for _ in range(2):
            c, _ = x.step(c, like, np.zeros(3), 0.1, 0.1)
        np.testing.assert_allclose(
            c[2], x.t.posterior(np.vstack([like, like]), {"eps": 0.1})
        )
