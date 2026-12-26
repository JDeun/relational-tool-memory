import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_rook as r


class ExactAffineSeparation(unittest.TestCase):
    def test_lift_can_raise_rank(self):
        points = [[0, 0], [0, 1], [1, 0]]
        self.assertEqual(r.eliminate(points)[0], 2)
        self.assertEqual(r.eliminate(r.lifted(points))[0], 3)
        self.assertEqual(r.eliminate([[0, 2], [0, 4]])[0], 1)

    def test_exact_binary64_conversion(self):
        x, y = 0.1, 0.1 + 2**-55
        self.assertNotEqual(r.lifted([[x]])[0][0], Q(1, 10))
        self.assertEqual(r.eliminate(r.lifted([[x], [y]]))[0], 2)

    def test_barycentric_witness_and_checks(self):
        p = [[0, 0], [1, 0], [0, 1]]
        other = [[0, 0], [0, Q(1, 2)], [1, 0]]
        report, q = r.certificate(p, other)
        self.assertTrue(report["certified"])
        self.assertEqual(q, [Q(1, 2), Q(1, 3), Q(1, 6)])
        with self.assertRaises(ArithmeticError):
            r.verify(p, other, [Q(1, 3)] * 3)
        with self.assertRaises(ArithmeticError):
            r.verify(p, other, [-1, 1, 1])

    def test_boundary_and_failed_tests(self):
        one = [[0], [2]]
        boundary = [[1], [3]]
        report, q = r.certificate(one, boundary)
        self.assertTrue(report["certified"])
        self.assertEqual(q, [0, 1])
        report, q = r.certificate(one, [[1], [4]])
        self.assertFalse(report["certified"])
        self.assertLess(report["minimum"], 0)
        self.assertIsNone(q)
        report, q = r.certificate([[1], [1]], one)
        self.assertEqual(report["rank"], 1)
        self.assertIsNone(q)

    def test_bidirectional_order_and_failure_not_separation(self):
        pos, neg = [[0], [4]], [[3], [4]]
        rows = [pos, pos, neg, neg, pos, [[0], [1]], [[2], [4]]]
        report, witness = r.geometry(rows, True)
        self.assertEqual(witness["weighted_sign"], "positive")
        self.assertEqual(witness["coefficients"], ["1/8", "7/8"])
        self.assertTrue(report["bands"]["16"]["negative"]["certified"])
        self.assertFalse(report["bands"]["8"]["negative"]["certified"])
        self.assertFalse(report["bands"]["20"]["certified"])
        self.assertEqual(r.summarize([report])["certified"], {"8": 1, "16": 1, "20": 0})

    def test_intersecting_triangles_can_fail_centroid_test(self):
        p = [[0, 0], [3, 0], [0, 3]]
        q = [[2, 0], [5, 0], [2, 3]]
        self.assertFalse(r.certificate(p, q)[0]["certified"])
        self.assertFalse(r.certificate(q, p)[0]["certified"])
        # The common point (2,0) is a vertex of q and lies on an edge of p.
        r.verify(p, [[2, 0]], [Q(1, 3), Q(2, 3), 0])
