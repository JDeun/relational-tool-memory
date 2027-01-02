import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_pinecone as p


class TestPinecone(unittest.TestCase):
    def test_moments(self):
        self.assertEqual(p.moments([1] * 8), (F(1, 2), F(1, 2), F(1, 4), F(1, 4)))
        with self.assertRaises(ValueError):
            p.moments([0] * 8)

    def test_linear(self):
        for i, h in enumerate(p.a.HYPS):
            m = p.moments([int(j == i) for j in range(8)])
            for u in p.a.CONTROL:
                self.assertEqual(p.numerator(m, u), p.a.response(h, u))

    def test_policy(self):
        w = (0, 3, 1, 0, 0, 0, 1, 2)
        for h in p.a.HIST:
            self.assertEqual(p.policy(p.moments(w), h), p.a.answer(w, h)[0])
