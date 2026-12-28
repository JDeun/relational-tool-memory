import unittest

import numpy as np
import rtm_repair_memodaydory_sunlitlark as t


class Edit(unittest.TestCase):
    def test_update(self):
        x, y = t.m.history(np.random.default_rng(87121), 8, 0)
        s = t.Ledger(x, y)
        z = s.counts.copy()
        self.assertTrue(s.edit(1, s.orig[1] ^ 1, 1, "event"))
        self.assertFalse(s.edit(1, s.orig[1], 1, "late"))
        self.assertTrue(s.edit(1, s.orig[1], 2, "undo"))
        np.testing.assert_array_equal(s.counts, z)
