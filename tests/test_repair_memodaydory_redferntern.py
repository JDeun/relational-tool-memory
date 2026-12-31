import unittest

import numpy as np
import rtm_repair_memodaydory_redferntern as r


class Enumerate(unittest.TestCase):
    def test_all(self):
        for idx in ((0, 1, 2, 3), (5, 1, 4, 2)):
            x, _p, inv = r.group((np.ones(5), np.array(idx), None))
            self.assertEqual(x.shape[0], 14)
            self.assertEqual(len(set(inv)), 14)

    def test_model(self):
        s = 280366001
        w, _ = r.f.develop(s + 30000, 1)
        m = r.b.reader(s + 40000, w, 1)
        bank = r.catalog(w)
        known = (
            np.array([1.0, 1.0, -1.0, -1.0, 1.0]),
            np.array([3, 4, 1, 0]),
            np.array([1, 0, 3, 2]),
        )
        pack = np.ones((10, 2)), known, np.full((20, 4), 0.25)
        post = np.full((10, 2), 0.05)
        p = r.lookup(post, pack, bank, m)
        q = r.v.h.predict(post, r.v.full(pack, w), m)["memory"]
        np.testing.assert_allclose(p, q, atol=1.0e-12, rtol=0)
        self.assertEqual(r.predict(post, pack, w, m, bank)[0], r.rank(q))
