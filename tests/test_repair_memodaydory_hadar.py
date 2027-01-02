import unittest

import rtm_repair_memodaydory_hadar as h


class TestHadar(unittest.TestCase):
    def test_tie(self):
        self.assertEqual(h.first(h.Q(1, 256), 2), 5)

    def test_zero(self):
        self.assertIsNone(h.first(0, 1))
        self.assertIsNone(h.first(1, 0))

    def test_direction(self):
        self.assertEqual(h.intervention("D"), ((37, 40), (13, 10)))
        self.assertEqual(h.intervention("U"), ((49, 46), (1, 4)))

    def test_update(self):
        law = {"A": {"now": [(1, 9)]}, "B": {"now": [(6, 4)]}}
        self.assertEqual(
            list(h.weighted(law, "now", "U")), [(325, 625, 490), (25, 25, 40)]
        )
