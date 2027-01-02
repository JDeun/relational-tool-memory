import unittest

import rtm_repair_memodaydory_whitegoshawk as t


class Checks(unittest.TestCase):
    def test_cached(self):
        self.assertEqual(t.prob((1, -1), 1, True), 0)
        self.assertEqual(t.prob((1, 1), 1, True), t.Q(3, 4))

    def test_fair(self):
        self.assertEqual(t.trial(t.Q(1, 2), 1, 1, False)["change"], 0)
