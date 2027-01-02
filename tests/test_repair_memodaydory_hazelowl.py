import unittest

import numpy as np
import rtm_repair_memodaydory_hazelowl as t


class Logged(unittest.TestCase):
    def test_weighting(self):
        rng = np.random.default_rng(88709)
        m = t.d.train(rng, 32)
        o, z = t.w.pool(rng, 24)
        raw = t.w.fire(o, z) @ np.array([2, 1])
        verified = z.change @ np.array([2, 1])
        b = len(raw)
        estimates = []
        for i in (0, 1):
            a = np.full(b, i)
            rec = t.w.Log(a, np.full(b, (0.2, 0.8)[i]), t.w.probe(o, z, a))
            estimates.append(t.gaps(m, o, rec, raw, verified)[2])
        results = [
            0.2 * estimates[0][k] + 0.8 * estimates[1][k]
            for k in ("plain", "known", "conditional")
        ]
        for v in results:
            np.testing.assert_allclose(v, results[0], atol=1.0e-12)
