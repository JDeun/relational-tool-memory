import unittest

import numpy as np
import rtm_repair_memodaydory_fairmistowl as r


class Transfer(unittest.TestCase):
    def test_symmetric(self):
        coef = r.m.torch.zeros((4, 3), dtype=r.m.torch.float64)
        ev = np.linspace(0.1, 0.9, 160).reshape(r.m.initial().shape)
        t = np.stack([ev, 1 - ev])
        z, v, _ = r.start([(t, 0, 1)], coef)
        y, w, _ = r.start([(t, 1, 1)], coef)
        np.testing.assert_array_equal(z[0], y[1])
        np.testing.assert_array_equal(v, w[::-1])

    def test_restore(self):
        seed = 290766001
        self.assertEqual(sum(r.assignment(seed, 0)), 4)
        coef = r.m.fit(seed + 50000, 1)[1]
        out = r.run(seed, 0, "stable", False, coef, True)
        self.assertEqual(len(out["trust"]), 21)
        self.assertEqual(out["scores"]["direct"], out["scores"]["memory"])
        self.assertEqual(out["scores"]["oracle"][:3], out["scores"]["invert"][:3])
