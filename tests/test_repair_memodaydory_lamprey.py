import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_lamprey as m


class Decisions(unittest.TestCase):
    def setUp(self):
        self.p = (Q(1, 4),) * 4

    def test_posterior(self):
        mass, p = m.update(self.p, -1, 1)
        self.assertEqual(mass, Q(1, 2))
        self.assertEqual(p, (Q(7, 16), Q(1, 16), Q(1, 16), Q(7, 16)))
        with self.assertRaises(ValueError):
            m.update(self.p, 0, 1)

    def test_one_probe(self):
        self.assertEqual(m.fixed(self.p, (1,), Q(1)).hits, Q(7, 8))
        self.assertEqual(m.fixed(self.p, (1,), Q(0)).hits, Q(1, 2))
        self.assertEqual(m.fixed(self.p, (1,), None).hits, Q(7, 16))

    def test_tie(self):
        opts = m.policy(self.p, 1, Q(1, 2), Q(3, 16), False)
        self.assertEqual([v.probe for v, _ in opts], [0, 1, -1])
        self.assertEqual(len({r for _, r in opts}), 1)

    def test_fixed_horizon(self):
        row = m.fixed(self.p, (1, -1), Q(1, 2))
        self.assertEqual(row.count, 2)
        self.assertEqual(row.hits, Q(7, 8))

    def test_hidden_path(self):
        node = m.fixed(self.p, (-1,), Q(0))
        events = list(m.paths(node, 2, Q(0)))
        self.assertEqual(sum(hit for _, hit, _ in events), Q(7, 8))
        self.assertEqual(sum(calls for _, _, calls in events), 1)

    def test_different_loss(self):
        p = (Q(1, 2), Q(), Q(1, 2), Q())
        self.assertEqual(m.stop(p, None).hits, Q(1, 2))
        self.assertEqual(m.stop(p, Q(1)).hits, 1)
