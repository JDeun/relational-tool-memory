import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_razorfish as f


class AggregateObservations(unittest.TestCase):
    def test_non_grid_inverse(self):
        point = Q(1, 7), Q(1, 9), Q(2, 9)
        self.assertEqual(f.invert(*f.rates(*point)), point)

    def test_uninformative_sensor(self):
        with self.assertRaises(ValueError):
            f.invert(Q(1, 2), Q(1, 2), Q(1, 3))

    def test_exhaustive_noise_for_hand_fixture(self):
        point = Q(1, 3), Q(1, 5), Q(1, 7)
        x, y, z = f.rates(*point)
        law = f.joint(*point)
        self.assertEqual(law[-1], x * y * z)
        self.assertEqual(f.marginal(law, 2)[-1], x * y)

    def test_marginal_order(self):
        law = (Q(), Q(), Q(1, 3), Q(), Q(), Q(2, 3), Q(), Q())
        self.assertEqual(f.marginal(law, 2), (0, Q(1, 3), Q(2, 3), 0))

    def test_variation(self):
        self.assertEqual(f.variation((Q(2, 7), Q(5, 7)), (Q(1, 7), Q(6, 7))), Q(1, 7))
