import unittest

import numpy as np
import rtm_repair_memodaydory_ternwren as a


class Trial(unittest.TestCase):
    def test_shape(self):
        self.assertEqual(len(a.ARMS), 10)
        self.assertEqual(len(set(a.modes(1, 1))), 10)
        with self.assertRaises(AssertionError):
            a.validate([], [])

    def test_all(self):
        rng = np.random.default_rng(119999001)
        _, _, base, _ = a.b.i.j.r.init(119999002)
        head = a.b.vec(rng.normal(size=(8, 6)))
        D = a.b.vec(rng.normal(size=(8, 4)))
        net, rho = a.gen.train(rng)
        system = base, head, D, net, rho, a.b.f.kernel(rho), a.gen.links(rng)
        par = {
            "eps": 0.15,
            "pair": (0.5, 0.25),
            "redraw": False,
            "risk": [0.05] * 8,
            "counts": np.ones((16, 16)).tolist(),
        }
        for k in a.ARMS:
            row, actions, _, _ = a.exercise(
                system, par, D, k, 119999003 - 60000, True, [0]
            )
            self.assertEqual(actions.shape, (1, 64))
            self.assertEqual(len(row["ns"][0]), 8)
            self.assertGreater(row["total"][0], row["cold"][0])
