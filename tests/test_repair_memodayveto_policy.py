"""Synthetic controls for the learned veto and the day-pair posterior."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayveto_policy as policy
import rtm_repair_memodayveto_score as scoring
from rtm_repair_memodaythird_plan import plan


class VetoPolicyTest(unittest.TestCase):
    def setUp(self):
        n = 8 * 4
        self.n = n
        panel = {
            "a": np.zeros((n, 4, 8), np.int64),
            "h": np.zeros((n, 8), np.int64),
            "item": np.full(n, 4),
            "korean": np.arange(n) % 2,
            "probes": np.tile([0, 1], (n, 1)),
            "receipts": np.zeros((n, 2), np.int64),
            "previous": np.where(np.arange(n) % 4, 0, -1),
        }
        # The first two diagnostics carry no information. The third and
        # target share a single keep decision that the extra receipt reveals.
        panel["h"][:, 2:5] = 1
        panel.update(plan(panel, 4))
        self.mask = panel["selected"][0]
        self.extra = np.where(panel["selected"][:1], 0, -1)
        self.bank = {100: panel, 101: {"extra": self.extra}}
        rng = np.random.default_rng(134)
        for k in (102, 103):
            self.bank[k] = {
                "logits": rng.standard_normal((3, n, 22, 4)).astype(np.float32)
            }
        self.data = SimpleNamespace(
            read=self.bank.__getitem__,
            TEST=(5, 8, 4, 0.05, 0.05, 0.95),
            MODELS=("m0", "m1"),
            REG="synthetic",
            PINS={i: str(i) for i in range(100, 105)},
            panel=lambda x: x,
        )

    def test_veto_prefers_third_on_tie_and_only_compares_the_candidates(self):
        posterior = np.array(
            [[0.1, 0.1, 0.8, 0], [0.25, 0.20, 0.55, 0], [0.1, 0.3, 0.6, 0]]
        )
        two = np.array([[0, 0, 0], [1, 1, 1]])
        three = 1 - two
        np.testing.assert_array_equal(
            policy._veto(two, three, posterior), [[1, 0, 1], [0, 0, 1]]
        )

    def test_columns_and_posterior_isolation(self):
        meta, before = policy.evaluate(self.data, 100)
        self.assertEqual(meta["run"], 104)
        self.assertEqual(meta["sources"], ["100", "101", "102", "103"])
        choice = before["choice"]
        self.assertEqual(choice.shape, (2, 3, self.n, 28))
        for j in range(2):
            expected = self.bank[102 + j]["logits"].argmax(-1)
            np.testing.assert_array_equal(choice[j, ..., :19], expected[..., :19])
            np.testing.assert_array_equal(choice[j, ..., 25:], expected[..., 19:])
        self.assertTrue((choice[..., 19] == 1).all())
        self.extra[0, self.mask] = 1
        _, after = policy.evaluate(self.data, 100)
        for key in ("filter", "noFeedback", "static", "prior"):
            np.testing.assert_array_equal(before[key], after[key])
        np.testing.assert_array_equal(after["testExtra"][0], after["filter"])
        for name, start in (("trainExtra", 20), ("testExtra", 22)):
            old, new = before[name], after[name]
            self.assertEqual(old.shape, (2, self.n, 4))
            np.testing.assert_array_equal(old[0], new[0])
            np.testing.assert_array_equal(old[0, ~self.mask], old[1, ~self.mask])
            np.testing.assert_array_equal(new[0, ~self.mask], new[1, ~self.mask])
            self.assertTrue((old[1, self.mask, 0] == 1).all())
            self.assertTrue((new[1, self.mask, 1] == 1).all())
            self.assertTrue(
                (after["choice"][..., start : start + 2] == new.argmax(-1).T).all()
            )
        a, b = choice[..., 2], choice[..., 1]
        post = before["trainExtra"][1]
        row = np.arange(self.n)
        np.testing.assert_array_equal(
            choice[..., 24], np.where(post[row, a] > post[row, b], a, b)
        )

    def test_reject_out_of_budget_and_repeated_diagnostic(self):
        for invalid in (
            np.tile(self.extra, (3, 1)),
            np.zeros_like(self.extra),
            np.full_like(self.extra, -1),
        ):
            self.bank[101]["extra"] = invalid
            with self.assertRaises(ValueError):
                policy.evaluate(self.data, 100)
        self.bank[101]["extra"] = self.extra
        self.bank[100]["sku"][0] = 0
        with self.assertRaises(ValueError):
            policy.evaluate(self.data, 100)

    def test_score_checks_third_receipt_before_grading(self):
        _, self.bank[104] = policy.evaluate(self.data, 100)
        panel = self.bank[100]
        zeros = np.zeros(self.n, np.int64)
        world = {
            "a": panel["a"],
            "h": panel["h"],
            "b": zeros,
            "y": np.zeros((self.n, 4, 8), int),
        }
        schedule = zeros, panel["item"], panel["korean"]
        tree = {"first": zeros, "second": np.ones((self.n, 4), int)}
        with (
            patch.object(scoring.matrix, "simulate", return_value=world),
            patch.object(scoring.store, "_schedule", return_value=schedule),
            patch.object(scoring, "_regimes", return_value=(zeros, zeros)),
            patch.object(scoring, "plan", return_value=tree),
            patch.object(scoring, "grade", return_value={}) as grade,
        ):
            meta, truth = scoring.evaluate(self.data, 100)
            self.assertEqual(meta["run"], 105)
            self.assertEqual(meta["sources"], ["100", "101", "104"])
            np.testing.assert_array_equal(truth["target"], zeros)
            self.extra[0, self.mask] = 1
            with self.assertRaises(AssertionError):
                scoring.evaluate(self.data, 100)
            grade.assert_called_once()
