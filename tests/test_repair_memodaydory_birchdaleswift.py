import unittest

import numpy as np
import rtm_repair_memodaydory_birchdaleswift as m


class Selection(unittest.TestCase):
    def test_direct(self):
        rng = np.random.default_rng(265166001)
        for _ in range(60):
            tabs = rng.random((3, 2, 2, 4))
            pool = np.eye(8)[rng.integers(4, size=8)]
            p = rng.dirichlet([0.8, 1.2])
            self.assertEqual(
                m.choose(tabs, pool, p, True), m.choose(tabs, pool, p, False)
            )

    def test_tie(self):
        tabs = np.ones((3, 2, 2, 4))
        self.assertEqual(m.choose(tabs, np.eye(8), m.v.OFF, True), 0)
