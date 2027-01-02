import unittest

import rtm_repair_memodaydory_longtaillark as t


class Causal(unittest.TestCase):
    def test_normalization(self):
        z = t.f.DEN
        self.assertEqual(t.f.summary((2 * z, z, z, z, z, z))["individual"], 1)
