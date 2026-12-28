import unittest

import numpy as np
import rtm_repair_memodaydory_merlotjay as m


class Cost(unittest.TestCase):
    def test_tree(self):
        rng = np.random.default_rng(93999001)
        tab = rng.dirichlet(np.ones(16))
        bits = m.b.f.S
        state, idx, _ = m.b.prev.write(tab, bits)
        np.testing.assert_allclose(m.tree(tab, bits), m.b.prev.restore(state, idx))

    def test_order(self):
        self.assertEqual(len(set(m.ARMS)), 4)
        with self.assertRaises(AssertionError):
            m.validate([], [])
