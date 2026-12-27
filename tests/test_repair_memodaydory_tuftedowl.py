import unittest

import rtm_repair_memodaydory_tuftedowl as t


class Size(unittest.TestCase):
    def test_threshold(self):
        self.assertEqual(t.edge(5, 20), -1)
        self.assertEqual(t.edge(6, 20), 0)

    def test_one(self):
        self.assertEqual(t.signs(1, t.Q(1, 2), t.Q(0), (0,))[0], (t.Q(5, 16),) * 2)
