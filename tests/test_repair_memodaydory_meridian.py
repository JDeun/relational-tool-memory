import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_meridian as m


class MeridianTests(unittest.TestCase):
    def test_posterior(self):
        self.assertEqual(m.posterior(1, 1), (49, 37, Q(43, 50)))
        self.assertEqual(m.posterior(1, 0), (1, 13, Q(7, 50)))

    def test_first_gain(self):
        base = m.Outcome(Q(1, 2), Q(1, 2), 0)
        nodes = {
            (0, 0): base,
            (1, 0): base._replace(diagnosis=Q(13, 14)),
            (1, 1): base._replace(diagnosis=Q(49, 86)),
        }
        self.assertEqual(m.solve(nodes, 1, 1, True)[1].diagnosis, Q(31, 50))
        self.assertEqual(m.solve(nodes, 1, 1, False)[1].count, 0)

    def test_tie(self):
        base = m.Outcome(Q(1, 2), Q(1, 2), 0)
        branch = base._replace(net=Q(65, 128))
        self.assertEqual(
            m.solve({(0, 0): base, (1, 0): branch, (1, 1): branch}, 1, 1, False)[1],
            base,
        )

    def test_zero_signal(self):
        pair = ((1, 0), (2, 0))
        row = (m.t.pool(pair), *pair, *pair)
        self.assertEqual(m.node(0, 0, [row], 3).net, Q(63, 128))
