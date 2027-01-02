"""Synthetic retrospective upper bounds, including simultaneous and close roots."""

import unittest
from fractions import Fraction
from unittest.mock import patch

import numpy as np
import rtm_repair_centered_bound as diagnostic
import rtm_repair_centered_decision as decision
import rtm_repair_centered_score as scorer


def brute(x, y, e):
    """Evaluate every distinct breakpoint and one exact point in each interval."""
    rows = [tuple(Fraction(float(t)) for t in v) for v in zip(x, y, e, strict=True)]
    roots = {Fraction(0), Fraction(1)}
    for a, b, _ in rows:
        if a + b and 0 < b / (a + b) < 1:
            roots.add(b / (a + b))
    values = sorted(roots)
    for i in range(len(values) - 1):
        roots.add((values[i] + values[i + 1]) / 2)

    def evaluate(q):
        score = Fraction(0)
        for a, b, c in rows:
            v = q * a - (1 - q) * b
            score += c * ((v > 0) - (v < 0))
        return float(score / len(rows))

    return max(evaluate(q) for q in roots), evaluate


class TestCenteredBound(unittest.TestCase):
    def test_exact_breakpoints(self):
        rng = np.random.default_rng(404)
        for _ in range(16):
            x, y, e = rng.integers(-3, 4, size=(3, 16)) / 4
            best, evaluate = brute(x, y, e)
            q, value = diagnostic.scan(x, y, e)
            self.assertEqual(evaluate(q), value)
            self.assertEqual(value, best)

        # With equal roots both signs move simultaneously, so opposite
        # preferences cancel for every weight.
        x = np.array([1.0, 1.0])
        y = np.array([1.0, 1.0])
        e = np.array([1.0, -1.0])
        self.assertEqual(diagnostic.scan(x, y, e)[1], 0)
        y[1] = np.nextafter(1.0, 2.0)
        q, value = diagnostic.scan(x, y, e)
        self.assertTrue(Fraction(1, 2) < q < Fraction(y[1]) / (1 + Fraction(y[1])))
        self.assertEqual(value, 1)

    def test_tie_only_at_endpoint(self):
        single = np.ones(1)
        zero = np.zeros(1)
        self.assertEqual(diagnostic.scan(single, zero, -single), (0, 0))
        self.assertEqual(diagnostic.scan(zero, single, single), (1, 0))
        self.assertEqual(diagnostic.scan(zero, zero, single), (0, 0))
        self.assertEqual(diagnostic.scan(single, -single, single), (0, 1))
        with self.assertRaises(ValueError):
            diagnostic.scan(single, single, np.array([np.nan]))

    def test_paired_oracles(self):
        # Every source sums to 0.75 on the first model. One common q
        # cannot select opposite actions on equally split trajectories.
        h = np.zeros((2, 48, 2, 2, 16, 2, 2))
        h[0] = [0.25, 0.5]
        e = np.ones((48, 2, 2, 16))
        e[..., ::2] = -1
        result = diagnostic.mixtures(h, e)
        np.testing.assert_allclose(result["cleanRate"], 0.8275)
        np.testing.assert_allclose(result["endpointRate"][0], 0.8275)
        np.testing.assert_allclose(result["endpointRate"][1], 0.61375)
        np.testing.assert_allclose(result["commonRate"], 0.61375)

    def test_full_report(self):
        rng = np.random.default_rng(810)
        h = rng.uniform(-0.5, 0.5, (2, 48, 2, 2, 16, 2, 2))
        edge = rng.uniform(-1, 1, (48, 2, 2, 16))
        margin = rng.normal(size=(2, 15, *edge.shape))
        margin[:, 10] = margin[:, 0]
        grade = scorer.score(margin, edge)
        lead = decision.differences(grade["rate"])
        dec = {
            "rate": grade["rate"],
            "lead": lead,
            **decision.decide(lead, grade["sign"]),
        }
        records = {6799: {"history": h}, 6803: grade, 6804: dec}
        with (
            patch.object(
                diagnostic.io, "load", side_effect=lambda path, key: records[key]
            ),
            patch.object(diagnostic, "PINS", {j: j for j in records}),
        ):
            meta, res = diagnostic.report()
        self.assertEqual(meta["run"], 6805)
        self.assertEqual(res["commonQExact"].shape, (2, 48, 2, 2))
        self.assertTrue((res["commonGain"] <= res["endpointGain"] + 1e-12).all())
        self.assertTrue((res["endpointGain"] <= res["cleanGain"] + 1e-12).all())
        self.assertLess(res["upperError"].max(), 1e-12)
        np.testing.assert_array_equal(res["edits"], res["needed"].max(-1))
        np.testing.assert_allclose(res["internalGain"], lead[..., 2], atol=1e-12)
        np.testing.assert_allclose(res["optimistic"], res["upper"].min(-1), atol=1e-12)
        for m, c, g in np.ndindex(2, 2, 2):
            i = 7 * m + 3 * c + g
            x, y = h[m, i, c, g].sum(-1).T
            best, evaluate = brute(x, y, edge[i, c, g])
            self.assertEqual(
                best, evaluate(Fraction(str(res["commonQExact"][m, i, c, g])))
            )
