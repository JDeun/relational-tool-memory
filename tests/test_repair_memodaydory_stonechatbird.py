import unittest

import rtm_repair_memodaydory_stonechatbird as k


class Tables(unittest.TestCase):
    def test_origin(self):
        self.assertEqual(k.study(0)["keys"], 1)
        self.assertEqual(k.study(1)["edits"], 8)
        self.assertEqual(k.study(1)["raw_bits"], 5)
