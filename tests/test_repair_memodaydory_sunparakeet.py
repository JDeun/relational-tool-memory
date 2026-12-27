import unittest

import rtm_repair_memodaydory_sunparakeet as s


class Safe(unittest.TestCase):
    def test_majority(self):
        v = (0, 1, 1, 1, 1)
        self.assertEqual(s.execute(0, (1, 1, 1), v, 0, False), (1, 0))
        self.assertEqual(s.execute(0, (1, 1, 1), v, 0, True), (0, 0))

    def test_known(self):
        self.assertEqual(s.execute(3, (0, 0, 0), (1, 1, 1, 0, 1), 3, True), (0, 0))
