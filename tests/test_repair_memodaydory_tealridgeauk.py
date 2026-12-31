import unittest

import numpy as np
import rtm_repair_memodaydory_tealridgeauk as r


class States(unittest.TestCase):
    def test_hazards(self):
        s = r.prior()
        for n in range(1, 25):
            s = r.transition(s, [0] * n)
            self.assertAlmostEqual(s.sum(), 1.0)
            self.assertAlmostEqual(s[..., 1, :, :].sum(), np.clip((n - 5) / 13, 0, 1))
            self.assertAlmostEqual(s[:, :, :, 0].sum(), np.clip((10 - n) / 5, 0, 1))
            self.assertAlmostEqual(s[:, :, :, 2].sum(), np.clip((n - 14) / 5, 0, 1))
            np.testing.assert_allclose(r.marginal(s).sum(2), 0.05)

    def test_votes(self):
        seed = 282166001
        w, _ = r.f.develop(seed + 30000, 1)
        m = r.b.reader(seed + 40000, w, 1)
        bank = r.lut.catalog(w)
        event = next(r.release(seed, 0, "return", True, 1))
        gm = r.marginal(r.prior())
        pre = r.q.tools.prepare(event, r.law(0), gm.sum(0))
        args = (gm, r.q.bits(event), pre[2], pre[4])
        np.testing.assert_allclose(r.forecast(*args), r.forecast(*args, True))
        result = r.run(seed, 2, "again", True, w, m, bank)
        self.assertAlmostEqual(result["trace"][0][1], 0.5)
