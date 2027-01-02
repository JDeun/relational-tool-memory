import unittest

import numpy as np
import rtm_repair_memodaydory_rainparrot as r


class Replace(unittest.TestCase):
    def test_action_not_counted_twice(self):
        mass = np.arange(1, 33, dtype=float).reshape(2, 16)
        x = r.State(None, (mass, None), np.zeros((2, 8)))
        x.install(mass)
        self.assertFalse(np.allclose(x.read(), r.core.norm(mass)))
        x.install(np.ones_like(mass) / 16)
        np.testing.assert_allclose(x.read(), r.core.norm(mass))
        x.done = True
        with self.assertRaises(ValueError):
            x.install(mass)
