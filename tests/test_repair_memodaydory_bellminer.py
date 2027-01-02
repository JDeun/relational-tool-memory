import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_bellminer as b


class Hand(unittest.TestCase):
    def test_condition_on_free_pair(self):
        h = F(1, 2)
        self.assertEqual(b.channels()[0], F(25, 32))
        self.assertEqual(b.updates(h, "disagree"), [(1, h)])
        # Conditional on agreement, L copies in (8/15)/(25/32) cases.
        self.assertEqual(
            b.updates(h, "agree"), [(F(247, 375), F(375, 494)), (F(128, 375), 0)]
        )
        self.assertEqual(
            b.updates(h, "force"), [(F(11, 32), F(7, 22)), (F(21, 32), F(25, 42))]
        )

    def test_one_opportunity_map(self):
        self.assertEqual(b.fixed("audit", 1, 1).identification, F(23, 30))
        self.assertEqual(b.fixed("force", 1, 1).identification, F(5, 8))
        self.assertEqual(b.fixed("audit", 0, 1), b.finish(F(1, 2), 1))

    def test_wait_and_stop_are_distinct(self):
        stop = b.finish(F(1, 2), 1)
        skip = b.finish(F(1, 2), 0).spend("skip")
        self.assertEqual(stop.net(3), skip.net(3))
        self.assertEqual((stop.skipped, stop.unused), (0, 1))
        self.assertEqual((skip.skipped, skip.unused), (1, 0))
        first, _ = b.optimize(3, limit=1, audit_only=True)
        self.assertEqual(first["disagree"], "stop")

    def test_screening(self):
        row = b.compare(100, limit=2)
        self.assertEqual(row["auditOnly"]["first"]["disagree"], "skip")
        self.assertGreater(row["auditOnly"]["skipped"], 0)
        self.assertEqual(row["auditOnly"]["forces"], 0)
        self.assertGreaterEqual(row["gainVsFixed"], 0)
