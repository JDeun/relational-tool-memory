import unittest

import numpy as np
import rtm_repair_memodaydory_cedarpetrel as c


class Routing(unittest.TestCase):
    def test_no_partner(self):
        tree = c.compile_route(np.ones((32, 32)))
        self.assertEqual(c.route(tree, 0, []), (0, 0))

    def test_first_read(self):
        lab = np.tile(np.arange(32) % 2, (32, 1))
        tree = c.compile_route(lab)
        for i, r in enumerate(c.g.R):
            j, n = c.route(tree, 0, r)
            self.assertEqual(n, 2)
            self.assertEqual(j % 2, c.K[i] % 2)

    def test_conditional(self):
        f = c.g.model(*c.g.WORLDS[0])
        p, _ = c.tables(f)
        self.assertEqual(p.shape, (32, 32, 3))
        self.assertTrue(np.all(abs(p.sum(2)) < 1))
