import unittest

import rtm_repair_memodaydory_commonloon as t


class Boundary(unittest.TestCase):
    def test_ties(self):
        self.assertTrue(t.active(t.V, -1))
        self.assertFalse(t.active(-t.V, 1))

    def test_zero(self):
        self.assertEqual(t.audit(0)["states"], 3)
        self.assertEqual(t.audit(1)["bits"], 0)
