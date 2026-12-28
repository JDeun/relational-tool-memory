import unittest

import rtm_repair_memodaydory_greywarbler as t


class Budget(unittest.TestCase):
    def test_tree(self):
        self.assertEqual(t.risk((0, 1, None), t.R)[0], t.Q(3, 2))
        self.assertEqual(t.risk((0, 1, None), (t.Q(1, 2),) * 3)[2], t.Q(1, 2))
        self.assertEqual(len(list(t.rules(False))), 49)
        self.assertEqual(len(list(t.rules(True))), 13)
