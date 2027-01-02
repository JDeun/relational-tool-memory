import unittest

import numpy as np
import rtm_repair_memodaydory_poplartern as a


class Action(unittest.TestCase):
    def test_uniform(self):
        rng = np.random.default_rng(92199001)
        m, rho = a.t.train(rng)
        k = a.f.kernel(rho)
        v, g, r = a.t.future(rng, a.f.links(rng), 0, 20)
        out = a.assess(m, k, a.h.E[40], v, g, r)
        for marks in out["counts"].values():
            self.assertEqual(marks, [0, 0])
