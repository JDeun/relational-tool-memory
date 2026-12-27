import unittest

import rtm_repair_memodaydory_cornbunting as t


class Observable(unittest.TestCase):
    def test_null(self):
        self.assertEqual(t.rank([[1, 2], [2, 4]]), 1)
        self.assertEqual(t.audit(3, 1), [3, 1, 1, 3])
