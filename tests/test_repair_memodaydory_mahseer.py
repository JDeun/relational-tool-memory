import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_mahseer as m


class MahseerTest(unittest.TestCase):
    def test_one_step(self):
        expected = m.Summary(
            (Q(1, 2), Q(1, 12), Q(1, 4), Q(1, 6)), ((1, -1, -1, 1),), Q(1, 2)
        )
        for fn in (m.latent, m.forward):
            self.assertEqual(fn((1,), (Q(1, 3),)), expected)

    def test_withdraw_keeps_transition(self):
        a = (Q(2, 5), Q(3, 8))
        raw = m.forward((-1, 1), a)
        removed = m.replace(m.extract(raw, 0), a[0], -1, 0)
        self.assertEqual(removed, m.extract(m.latent((0, 1), a), 0))
        self.assertEqual(removed.mean, (Q(1, 2), Q(-1, 2), Q(-1, 2), Q(1, 2)))
        self.assertEqual(m.replace(removed, a[0], 0, -1), m.extract(raw, 0))
        self.assertEqual(
            m.replace(removed, a[0], 0, 1), m.extract(m.latent((1, 1), a), 0)
        )

    def test_invert(self):
        a = Q(2, 5)
        law = m.forward((-1, 1), (a, a)).law
        self.assertEqual(m.recover_constant(law, 2, a), (-1, 1))
        with self.assertRaises(ValueError):
            m.recover_constant(law, 2, Q(1, 5))
