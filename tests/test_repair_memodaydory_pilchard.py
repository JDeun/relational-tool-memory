import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_pilchard as p


class PilchardTest(unittest.TestCase):
    def test_kernel(self):
        self.assertEqual(
            p.kernel((Q(1, 4), Q(-1, 4)), (Q(1, 2), Q(-1, 2))), (Q(3, 4), Q(1, 4))
        )
        with self.assertRaises(ValueError):
            p.kernel((Q(0), Q(0)), (Q(0), Q(0)))

    def test_one_site(self):
        original, mass = p.latent((1,), (Q(3, 5),))
        self.assertEqual(mass, Q(1, 2))
        self.assertEqual(original.plus, Q(4, 5))
        changed, ratio = p.flip(original, (Q(3, 5),))
        self.assertEqual(ratio, 1)
        self.assertEqual(changed.plus, Q(1, 5))

    def test_short_chain(self):
        strengths = (Q(1, 7), Q(2, 9), Q(3, 8))
        x, prob = p.latent((1, -1, -1), strengths)
        y, target = p.latent((-1, -1, 1), strengths)
        signed = (Q(1, 7), Q(0), Q(-3, 8))
        self.assertEqual(p.flip(x, signed), (y, target / prob))
        self.assertEqual(
            p.flip(x.project((0, 2)), signed[::2]), (y.project((0, 2)), target / prob)
        )
