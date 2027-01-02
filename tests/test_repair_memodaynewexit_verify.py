"""Synthetic tests for the held-out early-exit audit."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaybudgetexit_score as budget
import rtm_repair_memodaynewexit_verify as audit
from test_repair_memodaybudgetexit_verify import sample


class NewExitAuditTest(unittest.TestCase):
    def setUp(self):
        self.raw = [sample(), sample()]
        self.raw[0]["early"][3, 2:4, 1] = 1
        self.raw[1]["early"][3, 63, :] = 1
        ids = np.arange(64)
        self.truth = {"target": np.indices((64, 4)).sum(0) % 2, "source": ids % 2}
        self.ep = {
            "choice": self.truth["source"] ^ (ids >= 48),
            "group": np.minimum(ids // 16, 2),
        }
        pred = np.tile(self.truth["target"], (2, 5, 1, 1))
        # One net gain or loss in each bilingual pair, including offsetting flips.
        for m, a, b in ((0, 1, 3), (1, 3, 1)):
            pred[m, a, ::2, 2] ^= 1
            pred[m, a, 2, 1] ^= 1
            pred[m, b, 3, 1] ^= 1
        self.lock = {"pred": pred}
        self.score = budget.summarize(self.raw, self.lock, self.truth)
        by_group = np.tile([64, 64, 128], (2, 5, 1))
        by_domain = np.full((2, 5, 2), 128)
        by_language = np.full((2, 5, 2), 128)
        for m, a, b in ((0, 1, 3), (1, 3, 1)):
            by_group[m, a], by_group[m, b] = [55, 56, 112], [63, 64, 128]
            by_domain[m, a], by_domain[m, b] = [111, 112], [127, 128]
            by_language[m, a], by_language[m, b] = [95, 128], [128, 127]
        self.score.update(
            sourceHits=np.array(48),
            byGroup=by_group,
            byDomain=by_domain,
            byLanguage=by_language,
            flips=np.array([[33, 1], [1, 33]]),
            earlyRightWrong=np.array([[26, 8], [24, 12]]),
            ciHits=np.array([[32.0, 32.0], [-32.0, -32.0]]),
        )

    def check(self):
        return audit.verify(self.raw, self.ep, self.lock, self.truth, self.score)

    def test_counts_and_restated_gates(self):
        result = self.check()
        self.assertEqual(len(result), 19)
        np.testing.assert_array_equal(result["passed"], self.score["passed"])
        np.testing.assert_array_equal(result["byGroup"].sum(-1), result["hits"])

    def test_paired_question_draws_shared_across_models(self):
        change = np.random.default_rng(55).integers(-4, 5, (2, 64))
        draws = np.random.default_rng(894807).integers(32, size=(4096, 32))
        total = (change[:, 2 * draws] + change[:, 2 * draws + 1]).sum(-1)
        expected = np.percentile(total, [2.5, 97.5], axis=1).T
        np.testing.assert_array_equal(audit._interval(change), expected)

    def test_reject_corrupt_results(self):
        for key in (*sorted(audit.EXTRA), "exits", "goodput", "passed"):
            with self.subTest(key=key):
                value = self.score[key]
                self.score[key] = ~value if key == "passed" else value + 1
                with self.assertRaisesRegex(AssertionError, key):
                    self.check()
                self.score[key] = value
        del self.score["sourceHits"]
        with self.assertRaises(ValueError):
            self.check()

    def test_reject_bad_groups_or_source_codes(self):
        for mapping, key, invalid in (
            (self.ep, "group", 3),
            (self.ep, "choice", -1),
            (self.truth, "source", 2),
        ):
            with self.subTest(key=key):
                mapping[key][0] = invalid
                with self.assertRaises(ValueError):
                    self.check()
                mapping[key][0] = 0

    def test_report_replays_synthetic_inputs_only(self):
        synthetic = {
            8949: self.ep,
            8950: self.raw[0],
            8951: self.raw[1],
            8952: self.lock,
            8953: self.score,
        }
        with (
            patch.object(audit.data, "read", side_effect=synthetic.__getitem__),
            patch.object(audit.data, "labels", return_value=self.truth),
            patch.object(audit.data, "PINS", {k: str(k) for k in synthetic}),
        ):
            review, arrays = audit.report()
        self.assertEqual(review["run"], 8954)
        self.assertEqual(review["sources"], list(map(str, synthetic)))
        np.testing.assert_array_equal(arrays["reproduced"], [True, True])
        np.testing.assert_array_equal(arrays["passed"], self.score["passed"])
