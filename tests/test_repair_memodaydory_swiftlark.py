import unittest

import numpy as np
import rtm_repair_memodaydory_swiftlark as a


class Resource(unittest.TestCase):
    def test_rotation(self):
        for i, s in enumerate(a.SEEDS):
            self.assertEqual(a.order(s, "memory")[0], 4 * i)
        self.assertEqual(len(set(a.ARMS)), 9)
        with self.assertRaises(AssertionError):
            a.validate([], [])

    def test_episode(self):
        rng = np.random.default_rng(118599001)
        _, _, base, _ = a.b.i.j.r.init(118599002)
        head = a.b.vec(rng.normal(size=(8, 6)))
        D = a.b.vec(rng.normal(size=(8, 4)))
        net, rho = a.gen.train(rng)
        params = {"eps": 0.16, "pair": (0.5, 0.25), "redraw": False, "risk": [0.05] * 8}
        system = base, head, D, net, rho, a.b.f.kernel(rho), a.gen.links(rng)
        reader = D, a.trial.gate.layout(base, head), a.b.vec(rng.normal(size=31))
        for name in a.ARMS:
            ctx = a.engine.session(system, reader, name)
            row = a.arm_step(name, system, params, reader, ctx, (5, 2, 3), rng)
            self.assertEqual(len(row[1]), 64)
            self.assertEqual(len(row[3]), 6)
            self.assertEqual(sum(row[3][1:]), row[3][0])
