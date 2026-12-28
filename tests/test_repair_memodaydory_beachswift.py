import unittest

import numpy as np
import rtm_repair_memodaydory_beachswift as t


class Marginal(unittest.TestCase):
    def test_consistent(self):
        r, _ = t.c.wire(np.random.default_rng(87113), 7)
        z, _ = t.check(r)
        self.assertTrue((z.sum(2) == z[:, :1].sum(2)).all())
        self.assertEqual(z.shape, (8, 6, 2, 4))
