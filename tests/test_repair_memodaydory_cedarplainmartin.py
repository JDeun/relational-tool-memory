import unittest

import numpy as np
import rtm_repair_memodaydory_cedarplainmartin as e


class Allocation(unittest.TestCase):
    def test_once(self):
        f = e.Check(e.a.draw(166956001, 4, 8), 166956001)
        k = np.arange(16) % 3
        f.ask(k)
        self.assertEqual(f.source, 1)
        with self.assertRaises(AssertionError):
            f.ask(k)

    def test_exact(self):
        for k in e.a.a.CASES:
            w = e.a.draw(166956110 + k, k, 42)
            g, v = e.expected(*e.stats(w.obs))
            h, u, _ = e.exhaustive(w.obs)
            np.testing.assert_allclose(g, h, atol=1e-12)
            np.testing.assert_allclose(v, u, atol=1e-12)

    def test_vote(self):
        model = e.b.fit(166956002)
        for k in e.a.a.CASES:
            e.trial(166956210 + k, k, model, 40)
