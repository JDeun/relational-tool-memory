import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_cowfish as m


class SmallChecks(unittest.TestCase):
    def test_base_mass(self):
        for i, row in enumerate(m.WEIGHTS):
            self.assertEqual(sum(row), 64)
            self.assertEqual(
                sum(w for w, (r, _, t, _) in zip(row, m.STATES, strict=True) if r == t),
                32 * i,
            )

    def test_single_read(self):
        prior = (2, 3, 4)
        state = m.posterior(prior, ((1, 1),))
        self.assertEqual(state.mass, Q(5, 16))
        self.assertEqual(state.delta, m.mean(prior))
        self.assertEqual(m.terminal(state.delta, ()).answers, (1, 1, 1, 1))

    def test_correlated_sources(self):
        # Two positive source bits are likelier when they share a source.
        path = ((0, 1), (3, 1))
        self.assertEqual(m.posterior((0, 0, 1), path).mass, Q(25, 64))
        self.assertEqual(m.posterior((1, 0, 0), path).mass, Q(7, 64))

    def test_conditional_skip(self):
        paths = m.leaves((1, -1, 4))
        self.assertEqual(len(paths), 3)
        self.assertEqual(sum(m.posterior((1, 3, 5), p).mass for p in paths), 1)
        self.assertEqual(m.terminal(Q(2, 5), ((0, 1), (0, 0))).answers, (1, 1, 1, 1))
