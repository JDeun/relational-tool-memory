import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_rockling as r
import torch


class Matched(unittest.TestCase):
    def test_audit(self):
        rows = r.audit(r.BASE)
        self.assertEqual(len({v for row in rows for v in row.values()}), 72)
        with self.assertRaises(ValueError):
            r.audit((2305001, 2305003))
        with self.assertRaises(ValueError):
            r.audit((2305998,))
        self.assertEqual(len(r.ASSIGNMENTS), 96)
        self.assertEqual(sum(r.prior(role) for role in r.ASSIGNMENTS), 384)
        self.assertNotIn((1, 1, 1), r.ASSIGNMENTS)
        self.assertGreater(r.prior((1, 1, 1)), 0)
        for channel in range(3):
            for k, w in enumerate((4, 1, 1, 1, 1, 1, 1, 1, 1)):
                self.assertEqual(
                    sum(1 for p in r.ASSIGNMENTS if p[channel] == k), 8 * w
                )

    def test_accidental_layout_allowed(self):
        with patch.object(
            torch, "randint", return_value=torch.tensor([0, 4, 8])
        ) as draws:
            self.assertEqual(r.wire(3959101, "I").tolist(), [0, 1, 5])
        self.assertEqual(draws.call_count, 1)

    def test_equal_model_odds_and_lexicographic_ties(self):
        rows = ((1,) * 9,) * 3
        result = r.posterior(rows)
        r.crosscheck(rows, result)
        self.assertEqual(result.probability(), 0.5)
        self.assertEqual(result.maps["hard"], (0, 0, 0))
        self.assertEqual(result.maps["J"], (0, 1, 5))

    def test_support_and_large_masses(self):
        huge = 10**500
        for role in ((0, 1, 5), (1, 1, 1)):
            weights = tuple(
                tuple(huge if k == j else 1 for k in range(9)) for j in role
            )
            p = r.posterior(weights)
            self.assertEqual(p.maps["I"], role)
            self.assertIn(p.maps["J"], r.ASSIGNMENTS)
            self.assertGreater(p.j, 0)
            self.assertLessEqual(4 * p.j, p.i)
            self.assertEqual(p.maps["mixture"], role)
            self.assertGreater(p.probability(), 0)
            self.assertLessEqual(p.probability(), r.Fraction(9, 11))
            if role in r.ASSIGNMENTS:
                self.assertEqual(p.report(), 9 / 11)
            else:
                # Retain exact mass, reject a misleading zero in a float report.
                with self.assertRaises(ArithmeticError):
                    p.report()
        with self.assertRaises(ArithmeticError):
            r.posterior(((0,) * 9,) * 3)

    def test_channel_mass(self):
        x = torch.ones((1, 3, 5), dtype=torch.int8)
        log = r.g.Ledger(x, x)
        weights, _ = r.fit(log)
        self.assertEqual(weights[0], (256, 355, 355, 355, 355, 157, 157, 157, 157))
        evidence = r.evidence(log, False)
        self.assertEqual(evidence[0, 0, 0].tolist(), [192, 320])
        self.assertEqual(evidence[0, 0, 1].tolist(), [93, 485])
        self.assertEqual(evidence[0, 0, 5].tolist(), [291, 155])

    def test_half_is_distinct_from_bayesian_average(self):
        p = r.Posterior(800, 1, {})
        event = r.Event(p, ((300, 1), (500, 0)) + ((0, 0),) * 6)
        direction = (1, -1) + (1,) * 6
        vote = r.vote(event, direction)
        self.assertGreater(vote[2], 0)
        self.assertLess(vote[3], 0)
        self.assertEqual(vote[4], vote[0])

    def test_no_carry_or_future(self):
        role = torch.tensor([1, 0, 7])
        weights, _ = r.fit(r.draw(3959102, 4, role, True))
        log, q, _ = r.draw(3959103, 3, role, False)
        masses = r.evidence(log, False).tolist()
        events = [r.update(weights, row, True) for row in masses]
        first = r.answer(events, q[:, 0])
        with self.assertRaises(ValueError):
            r.answer(events, q)
        for i, row in enumerate(masses):
            local = r.update(weights, row)
            self.assertEqual(local, events[i])
            self.assertTrue(
                torch.equal(r.answer([local], q[i : i + 1, 0])[0], first[i])
            )

    def test_scoring(self):
        truth = torch.tensor([0, 2, 5])
        model = r.fit(r.draw(3959104, 4, truth, True))
        record, q, b = r.draw(3959105, 5, truth, False)
        stats = r.evaluate(model, record, q, b, truth)
        for side in r.summarize([stats, stats])["arms"].values():
            self.assertEqual(side["fixed"] - side["lost"], side["pair_gap"])
            self.assertEqual(side["individual_gap"], 2 * side["individual_loo_min"])
