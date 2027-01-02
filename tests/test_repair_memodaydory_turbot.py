import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_turbot as m


class CubeChecks(unittest.TestCase):
    def test_rational_rank(self):
        self.assertEqual(
            m.matrix_rank([(0, 2, 3), (1, 1, 1), (Q(1, 3), 1, Q(4, 3))]), 2
        )
        self.assertEqual(m.matrix_rank([(0, 0), (0, 1), (1, 1)]), 2)

    def test_sphere(self):
        q = m.sphere(Q(1, 3))
        self.assertEqual(q, (Q(4, 5), Q(3, 5), 0))
        self.assertEqual(m.dot(q, q), 1)
        self.assertEqual(m.signed(q, False), m.BASIS[1])
        with self.assertRaises(ValueError):
            m.signed((1, 1, 0), True)

    def test_noisy_linear(self):
        q = (Q(2, 3), Q(-2, 3), Q(1, 3))
        self.assertEqual(
            m.expansion(m.signed(q, True)), (0, Q(1, 3), Q(-1, 3), Q(1, 6), 0, 0, 0, 0)
        )
        self.assertEqual(m.expansion(m.signed(q, False))[-1], Q(1, 2))

    def test_noise_independent_even_on_same_query(self):
        q = m.AXES[1]
        self.assertEqual(
            m.joint(m.distribution(), q, q), (Q(5, 16), Q(3, 16), Q(3, 16), Q(5, 16))
        )
        with self.assertRaises(ValueError):
            m.distribution(corr=2)
