import unittest

import rtm_repair_memodaydory_tanpipit as r


class Gap(unittest.TestCase):
    def test_margin(self):
        self.assertFalse(r.safe(0.25, 0.8))
        self.assertTrue(r.safe(0.26, 0.8))
        self.assertFalse(r.safe(0.0, 1.0))

    def test_bound(self):
        for p in (0.45, 0.9, 0.99):
            for v in (0.01, 0.15, 0.8):
                if r.safe(v, p):
                    self.assertGreater(p * v - (1 - p), 0.0)
