import unittest

import rtm_repair_memodaydory_plumswift as s


class Delay(unittest.TestCase):
    def test_threshold(self):
        self.assertEqual(
            s.solve(s.Q(1), s.Q(1, 2), True), s.solve(s.Q(0), s.Q(1), False)
        )

    def test_change(self):
        self.assertEqual(s.read(1, (0, 1)), (1, -1))
