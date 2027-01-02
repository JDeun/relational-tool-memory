import unittest

import numpy as np
import rtm_repair_memodaydory_bayharborwren as r


class Collapse(unittest.TestCase):
    def test_trajectory(self):
        for shift in (0, 3, 7):
            state = r.initial()
            ref = r.x.prior()
            signs = []
            for n in range(1, 25):
                ev = 1.0 + (np.arange(20).reshape(10, 2) * (n + shift)) % 13
                mask = (np.arange(10) + n + shift) % 3 > 0
                signs.append(int((shift + n * n) % 5 > 1))
                obs = np.stack((ev, r.q.swap(ev, mask)))
                state = r.advance(state, obs, signs)
                ref = r.x.update(ref, ev, mask, signs)
                np.testing.assert_allclose(
                    r.marginal(state, n), r.x.marginal(ref), atol=1e-12
                )
                self.assertLessEqual(r.footprint(state), 1200)

    def test_return(self):
        seed = 284966001
        w, _ = r.f.develop(seed + 30000, 1)
        m = r.b.reader(seed + 40000, w, 1)
        models = r.d.fit(seed + 50000, 1)
        result = r.run(seed, 3, "return", True, w, m, r.lut.catalog(w), models)
        self.assertLess(result["error"], 1e-10)
        self.assertEqual(max(result["sizes"]), 1200)
