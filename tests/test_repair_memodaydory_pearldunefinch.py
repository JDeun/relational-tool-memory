import unittest

import numpy as np
import rtm_repair_memodaydory_pearldunefinch as x


class Bounds(unittest.TestCase):
    def test_numeric(self):
        rng = x.a.stream(268166001, 0, 0)
        pool = np.vstack([np.eye(4)] * 2)
        for i in range(128):
            mat = rng.random((3, 2, 2, 4))
            mat /= mat.sum((1, 3), keepdims=True)
            mat[1] = mat[0]
            if i % 5 == 0:
                mat[2] = mat[0]
            p = rng.dirichlet(np.ones(2))
            q = p if i % 4 == 0 else rng.dirichlet(np.ones(2))
            index, cert, _diff = x.decision(mat, pool, p, q)
            self.assertNotEqual(index, 1)
            a = mat[index, 0]
            x.answer(a / a.sum(), pool, p, q)
            if i % 5 == 0:
                self.assertTrue(cert)
        self.assertFalse(
            x.certificate(np.array([0.5, 0.5 + x.EPS / 2]), np.eye(2), np.zeros(2), 0)
        )

    def test_live(self):
        seed = 268166001
        params = x.h.fit(seed)
        r = x.trial(seed, 4, params, "absent")
        self.assertEqual(r["diag"]["revision"], 3)
        self.assertEqual(r["scores"]["separate"], r["scores"]["direct"])
        self.assertEqual(r["scores"]["fixed_reader"][4], r["diag"]["read_change"])
