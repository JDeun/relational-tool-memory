import unittest

import numpy as np
import rtm_repair_memodaydory_tawnyeagle as g


class Jump(unittest.TestCase):
    def test_reuse(self):
        self.assertEqual(g.probes((1, 1, 1), (0.5, 1.0))[0], 0.75)

    def test_independent(self):
        self.assertEqual(g.probes((1, 1, -1), (0.5, 0.0))[0], 0.5)

    def test_input(self):
        self.assertTrue(
            np.array_equal(
                g.normalize(np.array([[[1, -1, 1, 1]]])), np.array([[[1, -1]]])
            )
        )
