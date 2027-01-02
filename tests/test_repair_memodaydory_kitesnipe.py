import unittest

import numpy as np
import rtm_repair_memodaydory_kitesnipe as a


class Conditional(unittest.TestCase):
    def test_chain(self):
        rng = np.random.default_rng(119599001)
        v = rng.dirichlet(np.ones(96), 16)
        t = rng.dirichlet(np.ones(16), 16)
        p = rng.dirichlet(np.ones(16), 16)
        tab = a.belief(t, p)
        np.testing.assert_allclose(a.cell.direct(v, tab).sum(1), 1.0)
        self.assertEqual(len(set(a.ARMS)), 12)
