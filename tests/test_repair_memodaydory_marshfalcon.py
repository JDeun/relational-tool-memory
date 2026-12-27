import unittest

import rtm_repair_memodaydory_marshfalcon as m


class Ledger(unittest.TestCase):
    def test_duplicate(self):
        with self.assertRaises(ValueError):
            m.read(((1, 1, 1), (1, 1, -1)))

    def test_once(self):
        self.assertEqual(m.read(((0, 1, -1),)), (m.Q(3, 8), -1))
