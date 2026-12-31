import unittest

import numpy as np
import rtm_repair_memodaydory_junipershoreauk as j


class Factor(unittest.TestCase):
    def test_next(self):
        rng = np.random.default_rng(264166001)
        tabs = rng.random((3, 2, 2, 4))
        params = (None, None, rng.random((2, 9, 2, 8)), rng.random((2, 9, 2, 8)))
        for n in range(21):
            st = rng.dirichlet(np.ones(36)).reshape(3, 3, 2, 2)
            args = st, rng.integers(2, size=n).tolist(), (params,), tabs, (1, 0, 1)
            vals = []
            for free in (False, True):
                normal = j.next_scores(*args, False, free)
                np.testing.assert_allclose(
                    normal, j.next_scores(*args, True, free), atol=1e-12, rtol=0
                )
                vals.append(normal)
            self.assertTrue(np.all(vals[1] >= vals[0] - 1e-12))

    def test_gate(self):
        x = np.array([0.9, 0.902])
        self.assertIsNone(j.gate(x, x[::-1], 0.005))
        self.assertEqual(j.gate(x, x[::-1], 0)[:2], (1, 0))
        self.assertTrue(hasattr(j.p.h, "annotate"))
