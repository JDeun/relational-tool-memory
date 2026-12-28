import unittest

import numpy as np
import rtm_repair_memodaydory_nacreowl as e


class Pair(unittest.TestCase):
    def test_positions(self):
        self.assertEqual(len(e.I), 48)
        rng = np.random.default_rng(79799011)
        a = rng.random((9, 3, 8, 8))
        g = np.where(e.VALID, a, -10.0)
        for adaptive in (True, False):
            plan = e.choose(g, adaptive)
            ref = (
                (g.max(-1) * e.P[None, :, None]).sum(1).max(1)
                if adaptive
                else (g * e.P[None, :, None, None]).sum(1).max((1, 2))
            )
            np.testing.assert_allclose(e.value(g, plan), ref)

    def test_marginals(self):
        s = e.d.norm(np.random.default_rng(79799012).random((3, 768)))
        q = e.factorize(s)
        for arr in (e.d.TYPE, e.d.SIGN):
            np.testing.assert_allclose(q @ arr, s @ arr, atol=1.0e-12)
