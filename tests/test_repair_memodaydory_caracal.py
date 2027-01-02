import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_caracal as c


class Proof(unittest.TestCase):
    def test_horizon_zero(self):
        r = c.oracle(Q(1, 3), 4, False, 0)
        self.assertEqual(
            (r.zero, r.one, r.tree), (Q(1, 2), Q(1, 2), (None, -1, -1, -1))
        )

    def test_single(self):
        r = c.oracle(Q(1), 4, True, 1)
        self.assertEqual(r.one, Q(1, 2) + Q(5, 8) * Q(6, 16) - Q(1, 128))
        self.assertEqual(r.tree[0], 3)
        self.assertEqual(c.oracle(Q(0), 4, True, 1).tree[0], 1)

    def test_cross(self):
        pool = [c.Plan(Q(1), Q(0), ()), c.Plan(Q(0), Q(1, 2), ())]
        t, mixture = c.balance(lambda p: max(pool, key=lambda v: v.value(p)))
        self.assertEqual(t, Q(2, 3))
        self.assertEqual([w for w, _ in mixture], [Q(1, 3), Q(2, 3)])
        pool.append(c.Plan(Q(3, 4), Q(3, 4), ()))
        self.assertEqual(
            c.balance(lambda p: max(pool, key=lambda v: v.value(p)))[1],
            [(Q(1), pool[-1])],
        )

    def test_endpoint(self):
        for a, b, t in [(1, 3, 0), (4, 2, 1)]:
            plan = c.Plan(Q(a), Q(b), ())
            self.assertEqual(c.balance(lambda _, item=plan: item), (t, [(1, plan)]))

    def test_bad_weights(self):
        for prior in [Q(-1), Q(2)]:
            with self.assertRaises(ValueError):
                c.oracle(prior, 0, True, 1)
