"""Three hand-computed KNOT examples only."""

import unittest
from fractions import Fraction as F

from rtm_repair_memodaydory_knot_oracle import oracle


class OracleTests(unittest.TestCase):
    def test_empty_history_and_reversed_lanes(self):
        first = oracle(3, 6, 0, 0, 1)
        self.assertEqual(first["mass"], F(1, 2))
        self.assertEqual(first["remote"], F(3, 4))
        self.assertEqual(first["before"], F(7, 12))
        post = ((F(15, 28), F(13, 20)), (F(23, 60), F(61, 84)))
        self.assertEqual(first["post"], post)
        self.assertEqual(
            first["accuracy"], (F(7, 12), F(5, 12) * F(37, 60) + F(7, 12) * F(61, 84))
        )
        for k, (u, v) in enumerate(post):
            p = (F(5, 12), F(7, 12))[k]
            self.assertEqual(first["risk"][k], (1 - p) * u * (1 - u) + p * v * (1 - v))
        # A balanced count preserves symmetry. Its probability includes both
        # orders of the two requests, so P(count=1, cue=0)=19/100.
        second = oracle(6, 3, 2, 1, 0)
        self.assertEqual(second["mass"], F(19, 100))
        self.assertEqual(second["remote"], F(1, 4))
        self.assertEqual(second["before"], first["before"])
        for key in ("post", "risk", "accuracy"):
            self.assertEqual(second[key], first[key][::-1])

    def test_opposing_history_and_cue(self):
        # E[theta^2]=31/100. A previous local request and a remote cue
        # assign mass 31/400 to local and 57/400 to remote.
        out = oracle(6, 3, 1, 1, 1)
        self.assertEqual(out["mass"], F(11, 50))
        self.assertEqual(out["remote"], F(57, 88))
        self.assertEqual(out["before"], F(119, 264))

    def test_invalid_parameters(self):
        for args in (
            (2, 2, 0, 0, 0),
            (0, 2, 0, 0, 0),
            (2, 9, 0, 0, 0),
            (2, 3, 9, 0, 0),
            (2, 3, 1, -1, 0),
            (2, 3, 1, 2, 0),
            (2, 3, 1, 0, 2),
            (2, 3, 1, 0, True),
            (2, 3, 1.0, 0, 0),
        ):
            with self.assertRaises(ValueError):
                oracle(*args)
