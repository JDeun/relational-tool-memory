"""Hand checks of the inspection certificate, without device inputs."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_dunnock_cert as c
import rtm_repair_memodaydory_pochard_policy as p


class Certificate(unittest.TestCase):
    def test_interior_probe_despite_matching_endpoints(self):
        # The source prefers B even after a negative response. If B's value
        # is certain, no probe helps. If uncertain, directly check B.
        q, channel = 7 / 8, (3 / 8, 5 / 8)
        actions = [p.choose((0, x, 0, 1), q, channel) for x in (0, 0.5, 1)]
        self.assertEqual(actions, [0, 3, 0])
        self.assertIsNone(c.certify(0, 0, (0, 1), q, channel))

    def test_strict_certificates_in_physical_order(self):
        channel = (1 / 16, 15 / 16)
        for first in (0, 1):
            q = 7 / 8 if first else 1 / 8
            self.assertEqual(c.certify(first, 0.5, (0, 1), q, channel), 2 + first)
            self.assertEqual(c.certify(first, 0.5, (1, 0), q, channel), 2 + first)
            self.assertEqual(c.certify(first, 0, (0, 1), q, (0.5, 0.5)), 0)

    def test_strict_gap_at_the_fee_boundary(self):
        # Source always A. Checking A has net 7/8 - 1/64 near this prior.
        def act(x):
            return c.certify(0, x, (0, 1), 0, (0.25, 0.75))

        tie = 55 / 64
        self.assertIsNone(act(tie))
        self.assertIsNone(act(tie + 1e-12))
        self.assertIsNone(act(tie - 1e-12))
        self.assertEqual(act(tie + 1e-6), 0)
        self.assertEqual(act(tie - 1e-6), 2)

    def test_fixed_ending_and_invalid_numeric_input(self):
        for end in ((0.75, 1), (0, 0.5), (0.5, 0.5)):
            self.assertEqual(c.certify(1, 0.4, end, 0.5, [0, 1]), 0)
        self.assertIsNone(c.certify(1, float("nan"), (0, 1), 0.5, [0, 1]))

    def test_deduplicated_rational_vertices(self):
        left = tuple(map(F, (-1, 1, 0, 0, 1, 1)))
        right = tuple(map(F, (2, -2, 0, -1, 0, -1)))
        self.assertEqual(c.vertices(left, right), [0, F(1, 3), F(1, 2), 1])
