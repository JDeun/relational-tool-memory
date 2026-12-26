"""Synthetic calibration and decision checks for R5990 and R5991."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_clause_agreement as plan
import rtm_clause_agreement_score as score


class ClauseAgreement(unittest.TestCase):
    def setUp(self):
        self.order = np.argsort(plan.d.feed.shuffle())
        self.cal = self.order[64:96]
        self.held = self.order[96:]
        self.agree = np.zeros(192, dtype=bool)
        self.agree[self.cal[8:]] = True
        self.agree[self.held[::2]] = True
        self.margin = np.ones((2, 192))
        # The four crossings alternate sender, recipient, recipient, sender.
        signs = np.tile([1, -1, -1, 1], 8)
        self.margin[:, self.cal] = np.stack((signs, -signs))

    def test_count_quartets_once_ties_and_lower_bound(self):
        self.margin[:, self.cal[:4]] *= -1
        self.margin[:, self.cal[4:8]] = 0
        self.margin[1, self.cal[8]] = 0
        hit = np.array([0, 0.5, 7.5 / 8, 1, 1, 1, 1, 1])
        p, n, reliability, actual = plan.estimate(
            self.margin, self.agree, self.cal, True
        )
        np.testing.assert_array_equal(actual, hit)
        np.testing.assert_array_equal(n, [2, 6])
        np.testing.assert_array_equal(reliability, [0.5, (1 + hit[2:].sum()) / 8])
        np.testing.assert_array_equal(p[:, ~self.agree], 0.5)
        _, n, pooled, actual = plan.estimate(self.margin, self.agree, self.cal, False)
        np.testing.assert_array_equal(actual, hit)
        np.testing.assert_array_equal(n, [8, 0])
        np.testing.assert_array_equal(pooled, [(1 + hit.sum()) / 10, 0.5])

    def test_empty_category_ignores_notice_in_either_direction(self):
        for seen in (False, True):
            self.agree[self.cal] = seen
            p, n, r, _ = plan.estimate(self.margin, self.agree, self.cal, True)
            self.assertEqual(n[int(seen)], 8)
            self.assertEqual(r[int(seen)], 0.9)
            self.assertEqual(n[int(not seen)], 0)
            self.assertEqual(r[int(not seen)], 0.5)
            np.testing.assert_array_equal(p[:, self.agree != seen], 0.5)

    def test_sign_branch_magnitude_and_neutral_history(self):
        ids = self.held[:4]
        self.agree[ids] = True
        self.margin[:, ids] = [[0, -1, 2, 7], [1, -8, 0, -2]]
        with patch.object(plan.d.policy, "Q", np.array([0, 0.25, 0.5, 0.75, 1])):
            p, *_ = plan.estimate(self.margin, self.agree, self.cal, True)
            direction = np.array(
                [
                    [1, -1, 0, -1],
                    [0.5, -0.5, 0, -0.5],
                    [0, 0, 0, 0],
                    [0, -0.5, 0.5, 0.5],
                    [0, -1, 1, 1],
                ]
            )
            np.testing.assert_array_equal(p[:, ids], 0.5 + (7 / 8 - 0.5) * direction)
            other = plan.estimate(self.margin * 39.0, self.agree, self.cal, True)
            np.testing.assert_array_equal(other[0], p)

    def test_noncalibration_rows_cannot_change_fit(self):
        before = plan.estimate(self.margin, self.agree, self.cal, True)
        excluded = np.r_[self.order[:64], self.held]
        self.margin[:, excluded] *= -100
        self.agree[excluded] ^= True
        after = plan.estimate(self.margin, self.agree, self.cal, True)
        for i in (1, 2, 3):
            np.testing.assert_array_equal(before[i], after[i])
        np.testing.assert_array_equal(before[0][:, self.cal], after[0][:, self.cal])
        self.assertFalse(np.array_equal(before[0][:, excluded], after[0][:, excluded]))

    def test_axis_agreement_and_matched_inspection(self):
        rng = np.random.default_rng(5990)
        margins = np.broadcast_to(self.margin, (2, 7, 2, 192)).copy()
        margins[:, 4] *= rng.uniform(0.02, 15, size=(2, 2, 192))
        axes = np.ones((2, 3, 192, 2))
        axes[0, 2, ~self.agree, 0] = -1
        axes[0, 2, self.held[0], 1] = 0
        axes[0, 1:, self.held[2], 1] = 0
        sender = rng.uniform(size=(2, 9, 4, 192))
        result = plan.one({"margins": margins, "sender": sender}, {"axes": axes}, 0)
        expected = self.agree.copy()
        expected[self.held[0]] = False
        np.testing.assert_array_equal(result["agree"], expected)
        np.testing.assert_array_equal(result["sender"][5:], sender[0, [0, 4, 2, 8]])
        for name in ("decisions", "sender", "planned", "reliability"):
            for i, j in ((0, 1), (2, 3)):
                np.testing.assert_array_equal(result[name][i], result[name][j])

    def test_invalid_estimates(self):
        bad = self.agree.copy()
        bad[self.cal[1]] ^= True
        for margin, agree, cal in (
            (self.margin[0], self.agree, self.cal),
            (self.margin, self.agree[:191], self.cal),
            (self.margin, self.agree, self.cal[:-1]),
            (np.full_like(self.margin, np.nan), self.agree, self.cal),
            (self.margin, bad, self.cal),
        ):
            with self.assertRaises(ValueError):
                plan.estimate(margin, agree, cal, True)

    def test_synthetic_cost_candidate_and_unique_control(self):
        # Keep all external tools out of the test. The first two policies are
        # identical, while their three adoption controls pay one extra probe.
        choice = np.zeros((2, 9, 4, 192, 4, 3), dtype=int)
        choice[:, [2, 5, 6], :, :, :, 0] = 1
        choice[:, 1, :, self.order[:96], :, 0] = 3
        v = {
            "decisions": choice,
            "agree": np.ones((2, 192), bool),
            "q": plan.d.policy.Q,
        }
        status = np.zeros((2, 9, 4, 96, 4, 4), dtype=int)
        with patch.object(
            score.task, "execute", return_value={"status": status}
        ) as execute:
            out = score.compute(v)
            np.testing.assert_array_equal(
                execute.call_args.args[0], np.take(choice, self.held, axis=3)
            )
            np.testing.assert_allclose(
                out["cost"][:, [2, 5, 6]], 0.06, rtol=0, atol=1e-14
            )
            np.testing.assert_array_equal(out["prediction"], [True, True])
            np.testing.assert_array_equal(out["keep"], [True, True])
            np.testing.assert_array_equal(out["unique"], [False, False])
            choice[0, 1, :, :, :, 0] = 1
            changed = score.compute(v)
            np.testing.assert_array_equal(changed["unique"], [True, False])
            self.assertFalse(changed["prediction"][0])
            v["agree"][0, self.held[0]] = False
            with self.assertRaisesRegex(ValueError, "Unstable"):
                score.compute(v)
