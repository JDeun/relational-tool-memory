import unittest

import rtm_repair_memodaydory_nightwarbler as p


class Design(unittest.TestCase):
    def test_first(self):
        self.assertEqual(p.record(1)["plan"], "9/16")
        self.assertEqual(p.fixed([1, 0, 0, 0]), 4)

    def test_opposite(self):
        s = p.update(p.START, 1, 1)
        self.assertEqual(p.predict(s, 0, 1, 1), (1, 0))
        self.assertEqual(p.update(s, 1, 0)[1], (0, 0))
