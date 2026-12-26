"""Small exact boundary checks without evaluating the study grid."""

import unittest

from rtm_repair_memodaydory_tailmergecheck import _positive, verify


class TailMergeCheck(unittest.TestCase):
    def test_zero_and_identical_points(self):
        self.assertEqual(verify(0, 0, 1), (0, 0, 0, 0))
        self.assertEqual(verify(0, 1, -1), (1, 1, 1, 0))
        self.assertEqual(verify(1, 0, 1), (1, 0, 1, 0))
        self.assertEqual(verify(128, 0, 0), (0, 0, 0, 1))
        self.assertEqual(verify(128, -16, 0), (0, 0, 0, 1))
        self.assertEqual(verify(128, 16, 0), (1, 1, 1, 1))

    def test_cap_transition(self):
        # At b=0 the strict cap test reduces to 399*a² > 1024².
        self.assertEqual(verify(51, 0, 1), (1, 0, 1, 0))
        self.assertEqual(verify(52, 0, 1), (1, 1, 1, 1))
        self.assertEqual(verify(51, -16, 1), (1, 0, 1, 0))
        self.assertEqual(verify(52, -16, 1), (1, 0, 1, 1))

    def test_clipped_residual_changes_sign_in_both_directions(self):
        for a, positive in ((60, 0), (61, 1), (128, 1)):
            with self.subTest(a=a):
                self.assertEqual(verify(a, -1, 1), (1, positive, 1, 1))
                self.assertEqual(verify(a, 1, -1), (0, 1 - positive, 0, 1))

    def test_exact_radical_cancellation_is_nonpositive(self):
        for v in (-3, 3):
            u = -5 * v
            self.assertFalse(_positive(u, v, 25))
            self.assertFalse(_positive(u - 1, v, 25))
            self.assertTrue(_positive(u + 1, v, 25))

    def test_strict_python_integer_domains(self):
        for args in (
            (-1, 0, 0),
            (129, 0, 0),
            (0, -17, 0),
            (0, 17, 0),
            (0, 0, -2),
            (0, 0, 2),
            (True, 0, 0),
            (0, 1.0, 0),
            (0, 0, False),
            (None, 0, 0),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                verify(*args)
