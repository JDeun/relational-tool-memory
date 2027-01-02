"""ALHENA hand checks for individual paths and pricing choices."""

import unittest

import rtm_repair_memodaydory_alhena as a


class AlhenaTest(unittest.TestCase):
    def test_history_order(self):
        rows = a._histories((1, 1, -1), (1, -1, 1))
        self.assertEqual(rows[0b100], 49 * 13 * 13)
        self.assertEqual(rows[0b011], 1 * 37 * 37)
        self.assertEqual(sum(rows), 50**3)

    def test_fixed_event(self):
        self.assertEqual(
            a._slots((1, 1, -1), (1, -1, -1), 2, True, False), [400, 104, 296, 8, 392]
        )

    def test_new_j(self):
        for physical, fresh in ((False, False), (True, True), (False, True)):
            self.assertEqual(
                a._slots((1, 1, -1), (1, -1, -1), 2, physical, fresh),
                [400, 32, 368, 80, 320],
            )

    def test_vary_rate(self):
        self.assertEqual(a._slots((1, 1, -1), (1, -1, 1), 1, False, False)[2], 380)
        self.assertEqual(a._slots((1, 1, -1), (1, -1, 1), 3, False, False)[2], 356)

    def test_cost_and_tie(self):
        values = [(8,), (4,), (6,), (5,), (5,)]
        self.assertEqual(a._choose(values, 4, 1, 2), 0)
        self.assertEqual(a._choose(values, 4, 1, 3), 1)
        values[-1] = (6,)
        self.assertEqual(a._choose(values, 4, 1, 2), 2)
