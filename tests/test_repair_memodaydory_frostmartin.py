import unittest

import numpy as np
import rtm_repair_memodaydory_frostmartin as a


class Test(unittest.TestCase):
    def test_edit(self):
        rng = np.random.default_rng(119799001)
        _, _, base, _ = a.b.i.j.r.init(119799002)
        head = a.b.vec(rng.normal(size=(8, 6)))
        D = a.b.vec(rng.normal(size=(8, 4)))
        net, rho = a.g.train(rng)
        system = base, head, D, net, rho, a.b.f.kernel(rho), a.g.links(rng)
        params = {
            "eps": 0.12,
            "pair": (0.5, 0.25),
            "redraw": False,
            "risk": [0.05] * 8,
            "counts": np.ones((16, 16)).tolist(),
        }
        row = a.verify(
            system, D, params, *a.proj.draw(rng, system[-1], (2, 11, 4), 0.14, True)
        )
        self.assertEqual(row[-4:-1], [6, 30, 2])
