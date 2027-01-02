import unittest

import numpy as np
import rtm_repair_memodaydory_windmartin as t


class Paired(unittest.TestCase):
    def test_sign(self):
        self.assertEqual(t.signs([1] * 11 + [-1]), [11, 0, 1, "13/4096", True])
        self.assertEqual(t.signs([0, 0]), [0, 2, 0, "1", False])

    def test_match(self):
        r = np.random.default_rng(88455)
        row = t.test(r, t.c.fit(r, 64), t.h.fit_link(r, 64), 3, 32)
        self.assertEqual(row["choose"][6], row["rotate"][6])
        for v in row.values():
            self.assertEqual(row["choose"][2] - v[2], v[3] - v[4])
