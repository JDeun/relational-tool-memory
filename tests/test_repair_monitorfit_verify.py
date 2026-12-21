import unittest

import numpy as np
import rtm_repair_monitorfit_verify as v


class Verification(unittest.TestCase):
    def test_rebuild(self):
        q = np.random.default_rng(7332).random((8, 4, 16))
        signs = np.broadcast_to(
            v.p.H[None, :, :, None, None]
            * np.array([1, -1])[None, None, None, :, None],
            (8, 4, 2, 2, 16),
        )
        mean, pe, _ = v.p.fit()
        v.compare(
            v.rebuild(q, signs), {"state": v.p.decide(q, signs, mean, pe), "mean": mean}
        )

    def test_summary(self):
        a = np.random.default_rng(36).random((14, 8, 8, 2, 85))
        m = v.p.fit()[0]
        v.compare(v.summary(a, m), v.s.summarize(a, m))
        a.fill(0.5)
        v.compare(v.summary(a, m), v.s.summarize(a, m))
