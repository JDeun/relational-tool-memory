import unittest

import numpy as np
import rtm_repair_memodaydory_nightbuntingfinch as x


class Factor(unittest.TestCase):
    def test_restore(self):
        u = np.full((4, 16), 1 / 16)
        tab = np.eye(4, 16)
        c = np.array([0.1, 0.5, 0.9, 0.99])
        self.assertTrue(np.allclose(x.world.blend(tab, np.zeros(4)), u))
        self.assertTrue(np.allclose(x.world.blend(tab, c).sum(1), 1))
        self.assertFalse(
            np.allclose(x.core.norm(x.world.blend(tab, c) ** 2), x.world.blend(tab, c))
        )
