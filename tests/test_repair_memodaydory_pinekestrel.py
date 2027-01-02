import unittest

import numpy as np
import rtm_repair_memodaydory_pinekestrel as a


class Test(unittest.TestCase):
    def test_edit(self):
        rng = np.random.default_rng(121199001)
        _, _, base, _ = a.b.i.j.r.init(121199002)
        head = a.b.vec(rng.normal(size=(8, 6)))
        D = a.b.vec(rng.normal(size=(8, 4)))
        net, rho = a.g.train(rng)
        system = base, head, D, net, rho, a.b.f.kernel(rho), a.g.links(rng)
        params = {
            "eps": 0.12,
            "pair": (0.5, 0.25),
            "redraw": False,
            "risk": [0.05] * 8,
            "pair_error": [0, 2, -0.02],
            "scale": 0.25,
        }
        row = a.verify(
            system, D, params, *a.delta.draw(rng, system[-1], (2, 11, 4), 0.14, True)
        )
        self.assertEqual(row[-9:-3], [6, 38, 2, 6, 38, 2])
