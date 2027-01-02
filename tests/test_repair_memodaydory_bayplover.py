import unittest

import numpy as np
import rtm_repair_memodaydory_bayplover as b


class Switch(unittest.TestCase):
    def test_same(self):
        for a in b.PANEL:
            self.assertEqual(b.effect("single", a), b.effect("joint", a))

    def test_dead(self):
        self.assertEqual(b.effect("sealed", {2}, True), 0)

    def test_noise_free(self):
        def read(a=(), pilot=False):
            return np.full(40, b.effect("split", set(a), pilot))

        self.assertEqual(b.find(read, 2, True)[:2], (7, (0, 1)))
        self.assertEqual(b.find(read, 1, True)[1], ())

    def test_end(self):
        self.assertEqual(len(b.trial(703999891)), 7)
