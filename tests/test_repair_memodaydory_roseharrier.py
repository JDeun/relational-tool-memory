import unittest

import numpy as np
import rtm_repair_memodaydory_roseharrier as h


class Revisions(unittest.TestCase):
    def test_route(self):
        x = np.array([-0.7, 0.1, 0.5])
        a = h.run.Bank(None, (None, np.zeros((16,))), x)
        a.trace[:] = 0.0
        self.assertEqual(a.s.nbytes, 3072)
        self.assertFalse(np.shares_memory(a.s, x))
        self.assertAlmostEqual(x[0], -0.7)

    def test_offsets(self):
        self.assertEqual(h.world.paths()[11], (34, 24, 29))
        self.assertIs(h.run.world, h.world)
