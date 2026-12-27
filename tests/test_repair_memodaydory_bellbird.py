"""Hand examples of future report availability and edit replay."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_bellbird as b


class FutureQuestions(unittest.TestCase):
    def test_uniform_prior_and_availability(self):
        stats = b.stop(1, b.f.PRIOR, 0).stats
        out = b.metrics(stats, 8 * 256, 1, 1)
        self.assertEqual(out["withZ"], Q(57, 64))
        self.assertEqual(out["noZ"], Q(1, 2))
        self.assertEqual(out["hits"], Q(203, 256))
        self.assertEqual(out["cost"], 0)

    def test_known_copy(self):
        known = (0, 1, 0, 0, 0, 0, 0, 0)
        plan = b.search(2, known, 1, 4, 4, "adaptive")
        self.assertIsNone(plan.first)
        row = b.metrics(plan.stats, 256 * 64, 4, 4)
        self.assertEqual(row["withZ"], 1)
        self.assertEqual(row["noZ"], Q(3, 4))
        self.assertEqual(row["hypothesis"], 1)

    def test_one_y_action_no_report(self):
        plan = b.search(1, b.f.PRIOR, 1, 4, 4, "onlyY")
        self.assertEqual(plan.first, b.f.BASE)
        row = b.metrics(plan.stats, 8 * 256 * 64, 4, 4)
        self.assertEqual(row["cost"], Q(1, 64))
        self.assertEqual(row["noZ"], Q(41, 64))
        self.assertEqual(row["net"], Q(163, 256))
        self.assertEqual(row["copy"], Q(1, 2))

    def test_keep_later_event_and_split_changes(self):
        events = ((b.f.BASE, 1), (b.f.BASE, 1))
        w = b.f.update(1, b.f.update(1, b.f.PRIOR, *events[0]), *events[1])
        with_z, no_z, az, an = b.audit(1, events, w)
        self.assertEqual((with_z, no_z), (0, 1))
        self.assertEqual(az, 0)
        self.assertEqual(Q(an, 256 * sum(w)), Q(1, 4))

    def test_paths_respect_response_choice(self):
        action = ("10", True)
        plan = b.Plan((), action, (None, b.f.BASE, None, None))
        paths = list(b.paths(1, (), b.f.PRIOR, plan))
        self.assertEqual([len(events) for events, _ in paths], [1, 2, 2, 1, 1])
        self.assertEqual(
            sum(sum(w) * 64 ** (2 - len(events)) for events, w in paths), 8 * 64**2
        )

    def test_identification_does_not_charge(self):
        paid = b.Plan((0, 2000, 100, 0, 0, 0, 0))
        free = b.Plan((0, 0, 99, 0, 0, 0, 0))
        self.assertGreater(
            b.objective(paid, 1, 0, "identify"), b.objective(free, 1, 0, "identify")
        )
        self.assertLess(
            b.objective(paid, 1, 0, "adaptive"), b.objective(free, 1, 0, "adaptive")
        )


if __name__ == "__main__":
    unittest.main()
