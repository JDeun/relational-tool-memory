import unittest

import rtm_repair_memodaydory_ivoryfinch as t


class Cross(unittest.TestCase):
    def test_alias(self):
        self.assertTrue(t.np.array_equal(t.law(False)[3], t.law(False)[4]))
        self.assertFalse(t.np.array_equal(t.law(True)[3], t.law(True)[4]))
        self.assertTrue(t.np.array_equal(t.law(True)[2], t.law(True)[4]))
