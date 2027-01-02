import unittest

import rtm_repair_memodaydory_sedgetern as a


class Reset(unittest.TestCase):
    def test_common(self):
        self.assertEqual(set(a.law("XXYY", "U", a.Q(1, 3)).values()), {a.Q(1, 16)})

    def test_reset(self):
        for k in "XYU":
            self.assertEqual(set(a.law("XXYY", k, a.Q(1, 2)).values()), {a.Q(1, 16)})
