import unittest

import rtm_repair_memodaydory_whimbrelbird as w


class Signs(unittest.TestCase):
    def test_pair(self):
        a = w.trial(2, "E", "write")
        self.assertGreater(a["order"], a["count"])
        self.assertEqual(w.trial(2, "both", "write")["order"], w.Q(5, 8))

    def test_flat(self):
        self.assertEqual(w.trial(4, "M", "write")["count"], w.Q(3, 4))
