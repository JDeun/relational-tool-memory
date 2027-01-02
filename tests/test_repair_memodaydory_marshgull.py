import unittest

import rtm_repair_memodaydory_marshgull as t


class Audit(unittest.TestCase):
    def test_before(self):
        self.assertEqual(t.audit(0)["brier"], "21/100")
        self.assertEqual(t.audit(1, 3)["rows"][1][1], "729/730")
