import unittest

import rtm_repair_memodaydory_pineharrier as t


class Cases(unittest.TestCase):
    def test_sign(self):
        self.assertEqual(t.row("C01"), ((1, 1, 0, 1), 0))

    def test_archive(self):
        self.assertEqual(t.row("M", True), t.row("T"))
        self.assertNotEqual(t.row("C00"), t.row("T"))
