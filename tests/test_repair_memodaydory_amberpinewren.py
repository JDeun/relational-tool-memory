import unittest

import numpy as np
import rtm_repair_memodaydory_amberpinewren as r


class Proxy(unittest.TestCase):
    def test_pair(self):
        for flag in (0, 1):
            for i in range(6):
                for j in range(i + 1, 6):
                    a = r.a.BITS
                    for first in (0, 1):
                        obs = r.x.law(flag) * (a[:, i] == first)
                        pred = obs @ (a[:, j] == 1) / obs.sum(1)
                        p = r.pair_likelihood(
                            flag, first, 1, r.q.d.e.u.LINK[:, i, j].astype(bool), 1
                        )
                        np.testing.assert_allclose(p[:, 0], pred)
                        np.testing.assert_allclose(p[:, 1], 1 - pred)

    def test_error(self):
        seed = 282366001
        w, _ = r.f.develop(seed + 30000, 1)
        m = r.b.reader(seed + 40000, w, 1)
        bank = r.lut.catalog(w)
        value = r.run(seed, 3, "return", True, w, m, bank, r.q.j.h.fit(seed))
        for seq in value["loss"].values():
            self.assertEqual(len(seq), 24)
            self.assertAlmostEqual(seq[0][0], 0.5)
            self.assertTrue(np.min(seq) > -1e-10)
