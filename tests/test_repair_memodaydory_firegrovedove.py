import unittest

import numpy as np
import rtm_repair_memodaydory_firegrovedove as g


class Rebuild(unittest.TestCase):
    def test_bounds(self):
        for bad in [-1, 255, 256]:
            with self.assertRaises(ValueError):
                g.pack(np.array([bad]))

    def test_dtype(self):
        self.assertEqual(g.pack(np.arange(96)).dtype, np.uint8)

    def test_runs(self):
        trained = g.c.fit(177556001)
        for k in range(8):
            v = g.trial(177556101 + k, k, trained, 48)
            self.assertEqual(v["info"]["bytes"], [96 * 85, 96 * 85, 96 * 117])
