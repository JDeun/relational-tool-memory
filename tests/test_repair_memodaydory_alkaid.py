import unittest

import rtm_repair_memodaydory_alkaid as s


class TestAlkaid(unittest.TestCase):
    def test_sunk(self):
        self.assertEqual(s.decide([s.Q(1, 128), 0], 1), 0)

    def test_tie(self):
        self.assertEqual(s.decide([s.Q(1, 128)] * 2, 2), 7)

    def test_last(self):
        self.assertEqual(s.positions(35, 8), (38, 39))

    def test_no_test(self):
        self.assertEqual(s.decide([1, 1], 0), 0)

    def test_input_guard(self):
        with self.assertRaises(ValueError):
            s.bets(None, [0] * 5, [5, 4, 0, 0, 5])
