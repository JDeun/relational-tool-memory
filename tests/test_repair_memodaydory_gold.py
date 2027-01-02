import unittest
from fractions import Fraction as Q
from unittest.mock import Mock

import rtm_repair_memodaydory_gold as g


class Gold(unittest.TestCase):
    def test_quantized(self):
        self.assertEqual(g.margins([[0.0, 1 / 64], [0.5, 1.0]]), [[-64, -62], [0, 64]])

    def test_tie(self):
        self.assertEqual(g.bits([[0.5, 0.4999]]), [[1, 0]])

    def test_sign(self):
        policy = Mock()
        policy.plan.return_value = (0, "answer")
        self.assertEqual(g.select(policy, 0.75, Q(1, 8), Q(1, 128), 1), "answer")
        policy.plan.assert_called_once_with(Q(-1, 2), Q(1, 8), Q(1, 128))

    def test_precise(self):
        policy = Mock()
        policy.plan.return_value = (0, 0)
        g.select(policy, 0.75 + 2 ** (-40), Q(1, 8), 1, 0)
        self.assertEqual(policy.plan.call_args.args[0], Q(1, 2) + Q(1, 2**39))
