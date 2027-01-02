"""Synthetic comparisons for the post-registration R6797 diagnostic."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_pivot_bound as pivot


def inputs():
    rng = np.random.default_rng(2197)
    sign = rng.integers(-1, 2, (2, 13, 48, 2, 2, 16), dtype=np.int8)
    sign[:, 8] = sign[:, 0]
    edge = rng.uniform(-0.25, 0.25, (48, 2, 2, 16))
    return sign, edge


class TestPivotBound(unittest.TestCase):
    def test_ties_and_impossible(self):
        sign, edge = inputs()
        sign.fill(0)
        edge.fill(1)
        sign[0, 12, 0, 0, 0, 0] = -1
        sign[1, 9, :, 1, 1, :] = 1
        z = pivot.bound(sign, edge)
        self.assertEqual(z["conditionalCount"].sum(), 1)
        self.assertEqual(z["conditionalCount"][0, 0, 0], 1)
        self.assertAlmostEqual(z["disagreeConditional"][0, 0, 0], 1 / 768)
        self.assertAlmostEqual(z["upper"][0, 0, 0, 3], 0.21375 / 768)
        self.assertEqual(z["optimistic"][0, 0, 0], 0)
        self.assertEqual(z["edits"][0, 0, 0], 36)
        self.assertEqual(z["edits"][1, 1, 1], 769)
        self.assertEqual(z["infeasible"].sum(), 1)
        self.assertTrue(z["reject"].all())
        sign[0, 0, 0, 0, 0, 0] = -1
        with self.assertRaises(AssertionError):
            pivot.bound(sign, edge)

    def test_axes_and_reference(self):
        s, e = inputs()
        out = pivot.bound(s, e)
        for m, c, g, r in np.ndindex(2, 2, 2, 4):
            a = s[m, 0, :, c, g]
            b = s[m, 9 + r, :, c, g]
            law = e[:, c, g]
            gap = np.maximum(0, 0.21375 * (a - b) * law)
            self.assertAlmostEqual(out["upper"][m, c, g, r], gap.mean())
            self.assertAlmostEqual(out["disagree"][m, c, g, r], (a != b).mean())
        self.assertLess(out["upperError"].max(), 1e-12)
        with self.assertRaises(ValueError):
            pivot.bound(s, e[:12])

    def test_matching_old_wording(self):
        s, e = inputs()
        previous = np.zeros((2, 2, 7, 8, 2, 48, 4, 2, 16), np.int8)
        previous[:, :, 4, 0, 0, :, :2] = 1
        previous[:, :, 4, 1:, 1] = 1
        full = pivot.ceiling.bound(previous, np.concatenate([e, e], axis=1))
        raw = {k: np.stack([v, v]) for k, v in full.items()}
        old = {"optimistic": raw["upper"].min(-1), "edits": raw["needed"].max(-1)}
        grade = pivot.decision.score.score(
            s.astype(float), np.zeros((2, 2, 4, *e.shape)), e
        )
        decision = {
            "rate": grade["rate"],
            "lead": pivot.decision.differences(grade["rate"]),
        }
        records = {
            6779: {"sign": previous},
            6788: raw,
            6790: old,
            6795: grade,
            6796: decision,
        }
        with (
            patch.object(pivot.io, "load", side_effect=lambda path, key: records[key]),
            patch.object(pivot, "PINS", {n: n for n in records}),
        ):
            meta, result = pivot.report()
            self.assertEqual(meta["cases"], 768)
            self.assertEqual(meta["priorAllCases"], 6144)
            np.testing.assert_array_equal(result["priorFirstDisagree"], 1)
            np.testing.assert_array_equal(result["priorAllDisagree"], 1 / 8)
            self.assertEqual(result["priorFirstEdits"].shape, (2, 2, 2, 2))
            decision["lead"][0, 0, 0, -1] += 0.01
            with self.assertRaises(AssertionError):
                pivot.report()
