import unittest
from collections import Counter
from fractions import Fraction

import rtm_repair_memodaydory_oak as o


class Oak(unittest.TestCase):
    def test_signs(self):
        for r, readings in [(-1, (-1, -1, 1)), (1, (1, 1, 1))]:
            abc, actions, truth, mass = o.event((1, -1, r, -1, 1, 1, 1, -1, 1, 1, -1))
            self.assertEqual(abc, readings)
            self.assertEqual(actions, (-1, -1, -1, -r))
            self.assertEqual(truth, (1, -1))
            self.assertEqual(mass, 3 * 7 * 7 * 15 * 3 * 13 * 7)

    def test_answer_tie(self):
        s, answer = o.terminal(Counter({(-1, 1): 1, (1, -1): 1}))
        self.assertEqual(answer, (1, -1, -1))
        self.assertEqual(s.metrics()["hit"], Fraction(2, 3))

    def test_cost_tie_stops(self):
        world = Counter({((1, 1, 1, 1), (1, 1)): 63, ((-1, -1, -1, -1), (-1, 1)): 1})
        fixed, (score, policy) = o.evaluate(world)
        self.assertIn("answer", policy)
        self.assertEqual(score.net_units, fixed[(0,)].net_units)

    def test_no_free_unseen_evidence(self):
        world = Counter({((1, 1, 1, 1), (1, -1)): 1, ((-1, -1, 1, 1), (-1, 1)): 1})
        fixed, (score, policy) = o.evaluate(world)
        self.assertEqual(policy["action"], "U")
        self.assertEqual(score.metrics()["net"], Fraction(63, 64))
        self.assertEqual(fixed[()].joint, 1)
        self.assertEqual(fixed[(3,)].joint, 1)
        self.assertEqual(fixed[(0, 1)].metrics()["calls"], 2)

    def test_response_specific_second_action(self):
        world = Counter(
            {
                ((-1, -1, 1, 1), (-1, -1)): 1,
                ((-1, 1, 1, 1), (-1, 1)): 1,
                ((1, 1, -1, 1), (1, -1)): 1,
                ((1, 1, 1, 1), (1, 1)): 1,
            }
        )
        _, (score, policy) = o.evaluate(world)
        self.assertEqual(policy["action"], "U")
        self.assertEqual(policy["branches"]["-1"]["action"], "V")
        self.assertEqual(policy["branches"]["1"]["action"], "P")
        self.assertEqual(score.metrics()["joint"], 1)
        self.assertEqual(score.metrics()["V"], Fraction(1, 2))

    def test_prefix(self):
        self.assertEqual(o.PLANS[:3], ((), (0,), (0, 1)))
        self.assertEqual(len(o.PLANS), 11)
