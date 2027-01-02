import unittest

import rtm_repair_memodaydory_anhinga as a


class Hand(unittest.TestCase):
    def test_signed_channel(self):
        point = a.Point(0, 4, 0, 4, 4, 1, 15)
        choice, skipped, evaluated = a.prune(point)
        self.assertEqual(
            (choice, skipped, evaluated), (a.Choice(1, (0, 1)), (2, 3), (1,))
        )
        pos = a.compare(point)
        self.assertEqual(pos["utilityUnits"], 59 * a.D // 64)
        self.assertEqual(pos["zeroMean"], 1)
        opposite = point._replace(s0=15, s1=1)
        self.assertEqual(a.prune(opposite)[0], a.Choice(1, (1, 0)))
        neg = a.compare(opposite)
        self.assertEqual(neg["fixedRegretUnits"], 56 * a.D // 64)
        self.assertEqual(neg["directionLossBelowStopUnits"], 29 * a.D // 64)

    def test_asymmetric_nonzero(self):
        point = a.Point(0, 4, 0, 4, 3, 3, 9)
        self.assertEqual(a.mean(point), -16)
        self.assertEqual(a.factors(point)[0], (-22, 1440))
        self.assertEqual(a.prune(point)[0], a.Choice(1, (0, 1)))
        self.assertEqual(a.compare(point)["utilityUnits"], 45 * a.D // 64)

    def test_command_tie(self):
        point = a.Point(2, 2, 0, 4, 4, 6, 10)
        self.assertEqual(a.prune(point), (a.Choice(2, (0, 1)), (1, 3), (2,)))
        stats = a.compare(point)
        self.assertEqual(stats["topActionTies"], 1)
        self.assertEqual(stats["utilityUnits"], 43 * a.D // 64)
        self.assertEqual(stats["bounded_B"], 1)

    def test_constant_ignores_commands(self):
        # Sentinel missing probabilities must not be dereferenced.
        self.assertEqual(
            a.prune(a.Point(None, None, 0, 2, None, None, None)),
            (a.Choice(0, (0, 0)), (), ()),
        )
        self.assertEqual(
            a.prune(a.Point(None, None, 3, 4, None, None, None)),
            (a.Choice(0, (1, 1)), (), ()),
        )
        stats = a.compare(a.Point(1, 2, 2, 2, 3, 10, 6))
        self.assertEqual(stats["tieReports"], 6)
        self.assertEqual(stats["flatSkips"], 3)
        self.assertEqual(stats["bounds"], 0)
        self.assertEqual(stats["utilityUnits"], a.D // 2)

    def test_cancellation(self):
        # A near-threshold source conditional is opposed by the prior mean.
        p = a.Point(0, 4, 0, 4, 5, 3, 9)
        self.assertEqual(a.mean(p), 16)
        self.assertEqual(a.factors(p)[0], (-10, 1440))
        self.assertEqual(a.compare(p)["utilityUnits"], 41 * a.D // 64)
        # With q=1/8, both posterior decisions are negative even after inspecting.
        q = p._replace(q=1)
        self.assertEqual(a.prune(q)[0], a.Choice(0, (0, 0)))
        stats = a.compare(q)
        self.assertEqual(stats["sourceBeatsStop"], 0)
        self.assertEqual(stats["gainUnits"], 0)
        self.assertEqual(a.decide(1, -64), (1, 0))
