import unittest

import rtm_repair_memodaydory_ashibis as a


class Test(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(a.exact(), ["29/40", "49/40", "31/40", "3/4"])
        self.assertEqual(a.trial(115999001)["excess"], 0.0)
