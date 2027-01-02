import unittest

import rtm_repair_memodaydory_lutetium as l


class Lutetium(unittest.TestCase):
    def test_known(self):
        self.assertEqual(l.evaluate(1, "known")["error"], l.Q(7, 20))

    def test_one(self):
        self.assertEqual(l.evaluate(1, "retained")["error"], l.Q(1, 2))

    def test_anchor(self):
        self.assertEqual(l.evaluate(0, "anchor")["loss"], l.Q(33, 64))

    def test_shared(self):
        self.assertEqual(l.evaluate(2, "exchangeable")["error"], l.Q(1, 2))

    def test_vote(self):
        self.assertEqual(l.rank(3, 0, "anchor"), l.rank(3, 2, "anchor"))
