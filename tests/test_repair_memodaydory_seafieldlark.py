import unittest

import numpy as np
import rtm_repair_memodaydory_seafieldlark as f


class TestExact(unittest.TestCase):
    def test_ties(self):
        for n in (4, 6, 8, 16):
            v = np.ones((4, 2, n))
            v[:, 0, 3:] = 0
            v[:, 1, -1] += 1.0e-13
            for pi in (f.r.FLAT, f.r.NEG, f.r.POS):
                np.testing.assert_array_equal(
                    f.sparse(v, pi)[0], f.b.answer(f.b.direct(v, pi))
                )

    def test_random(self):
        rng = np.random.default_rng(163156001)
        for n in (4, 6, 8, 16):
            v = rng.random((128, 2, n))
            v[:, 0, 3:] = 0
            v[:40, 0] = 0
            np.testing.assert_array_equal(
                f.sparse(v, f.r.POS)[0], f.b.answer(f.b.direct(v, f.r.POS))
            )

    def test_all(self):
        model = f.b.fit(163156010)
        for k in f.a.CASES:
            self.assertLess(f.trial(163156100 + k, k, model, 128)["error"], 2.0e-12)
