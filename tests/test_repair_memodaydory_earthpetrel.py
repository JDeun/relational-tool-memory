import unittest

import rtm_repair_memodaydory_earthpetrel as t


class Fixture(unittest.TestCase):
    def test_modes(self):
        for rows in t.study(714, 2, 3):
            for group in rows.values():
                for row in group:
                    self.assertEqual(sum(row[:3]), 3)
