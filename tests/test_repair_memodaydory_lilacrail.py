import unittest

import numpy as np
import rtm_repair_memodaydory_lilacrail as t


class Signatures(unittest.TestCase):
    def test_indices(self):
        for i in range(8):
            self.assertTrue(
                (t.READ[t.fold(self.r)[i].sum(1) > 0, :2] == t.LIFE[i, :2]).all()
            )

    def setUp(self):
        self.r, _ = t.wire(np.random.default_rng(87111), 5)

    def test_no_query(self):
        _, old, _, p, a = self.r
        self.assertEqual(len(set(np.r_[old, p, a])), 11)
        self.assertTrue(np.array_equal(t.full(self.r), t.fold(self.r)))
