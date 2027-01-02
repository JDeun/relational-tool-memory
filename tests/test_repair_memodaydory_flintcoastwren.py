import unittest

import numpy as np
import rtm_repair_memodaydory_flintcoastwren as a


class TestVertex(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(a.GRID.shape, (12, 3))
        np.testing.assert_array_equal(a.GRID.sum(1), np.ones(12))

    def test_roles(self):
        plan, lookup = a.tables()
        (tags, stream), r = a.generate(157056001, 24, a.ENV[0])
        _, addr = a.z.history(stream, plan, 24)
        roles, act = a.vertices(lookup, addr, tags, r, 0.075)
        np.testing.assert_allclose(roles.sum(-1), 1)
        np.testing.assert_allclose(act.sum(-1), 1)
        np.testing.assert_allclose(a.mix(roles, [0.0, 0.0, 1.0]), np.tile(r, (24, 1)))

    def test_expand(self):
        plan, table = a.tables()
        for i, env in enumerate(a.ENV):
            out = a.trial(157056010 + i, env, plan, table, 64)
            self.assertLess(out[-1], 2.0e-12)
            self.assertLessEqual(out[5], out[3])

    def test_coin(self):
        np.testing.assert_array_equal(
            a.choice(np.array([-1.0e-14, 1.0e-14, -1.0, 1.0]), np.array([1, 0, 1, 0])),
            [1, 0, 0, 1],
        )
