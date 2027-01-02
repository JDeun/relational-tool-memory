from fractions import Fraction as Q
from unittest import TestCase

import rtm_repair_memodaydory_ribbonray as r


class Check(TestCase):
    m = r.Model("single", Q(1, 2), Q(1, 3), Q(1), Q(1, 3))

    def test_start(self):
        a = r.start(self.m)
        b = r.start(self.m._replace(kind="common"))
        self.assertEqual(a, (2, 1, 1, 0) * 2)
        self.assertEqual(b, (3, 0, 0, 1) * 2)
        self.assertEqual(r.answer(a), 1)

    def test_observation(self):
        s = (0, 1, 0, 0, 0, 0, 0, 0)
        for t, want in enumerate((25, 7)):
            resp = list(r.outcomes(self.m, t, s, 2))
            self.assertEqual(sum(p for _, p, _ in resp), 1)
            self.assertEqual(resp[0], ((1, 1), Q(want, 32) ** 2, s))

    def test_transition(self):
        s = (1, 0, 0, 0, 0, 0, 0, 0)
        self.assertEqual(r.step(self.m, s), (2, 0, 0, 0, 1, 0, 0, 0))
        self.assertEqual(r.choose(self.m, 3, s), (0, 1))

    def test_no_free_evidence(self):
        q = r.start(self.m)
        self.assertEqual(list(r.outcomes(self.m, 3, q, 0)), [((), 1, q)])
        self.assertEqual(r.choose(self.m, 3, q), (0, Q(1, 2)))
        with self.assertRaises(ValueError):
            r.ray([0] * 8)
