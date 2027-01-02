import unittest

import numpy as np
import rtm_repair_memodaydory_hazelsnipe as a


class Trial(unittest.TestCase):
    def test_shape(self):
        self.assertEqual(len(a.ARMS), 11)
        self.assertEqual(len(set(a.modes(1, 1))), 11)
        with self.assertRaises(AssertionError):
            a.validate([], [])

    def test_all(self):
        rng = np.random.default_rng(121399001)
        _, _, base, _ = a.b.i.j.r.init(121399002)
        head = a.b.vec(rng.normal(size=(8, 6)))
        D = a.b.vec(rng.normal(size=(8, 4)))
        net, rho = a.gen.train(rng)
        system = base, head, D, net, rho, a.b.f.kernel(rho), a.gen.links(rng)
        par = {
            "eps": 0.15,
            "pair": (0.5, 0.25),
            "redraw": False,
            "risk": [0.05] * 8,
            "pair_error": [0, 1, 0.01],
            "scale": 1,
        }
        for k in a.ARMS:
            row, actions, _, _ = a.exercise(
                system, par, D, k, 121399003 - 60000, True, [0]
            )
            self.assertEqual(actions.shape, (1, 64))
            self.assertEqual(len(row["ns"][0]), 8)
            self.assertGreater(row["total"][0], row["cold"][0])
