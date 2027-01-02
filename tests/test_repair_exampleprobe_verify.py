"""Synthetic readers with known errors, abstentions, ties and failed calls."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_exampleprobe_verify as audit
from test_repair_casewrite_verify import fixture


class ExampleAudit(unittest.TestCase):
    def setUp(self):
        self.old, _ = fixture()
        self.data = audit.src.prev.panel(self.old)
        self.index = self.data["index"]
        truth = 1 - 2 * self.index[:, 2]
        choices = np.zeros((2, 2, 9, 64), dtype=float)
        choices[0, 0, 0] = truth
        choices[0, 0, 2] = -truth
        choices[1, 0, 2] = np.where(self.index[:, 0] == 0, -truth, truth)
        choices[:, 0, 8] = truth
        self.readers = {"choice": choices}
        parsed = self.data["example"].copy()
        self.extracted = {
            s: tuple(x)
            for row, x in zip(self.data["prompt"], parsed, strict=True)
            for s in row
        }
        self.enterContext(
            patch.object(audit.src, "parse", side_effect=self.extracted.get)
        )
        self.policy = self.prepare(parsed)
        self.previous = {"rate": np.zeros((5, 5, 5, 2, 9, 64))}
        for i, q in enumerate((0.0, 0.05, 0.3, 0.5, 1.0)):
            miss = 0.01 + 0.8 * q
            self.previous["rate"][i, 1, 0] = 0.5 + (0.5 - miss) * choices[:, 0] * truth

    def prepare(self, parsed):
        groups = self.index[:, 0]
        active, observed, failed = audit.src.outcomes(
            groups, parsed, self.data["inputs"]
        )
        action = audit.src.decide(
            self.readers["choice"][:, 0],
            self.data["signal"][groups, :, 2].T,
            active,
            observed,
            failed,
            parsed[:, 1],
        )
        return {
            "parsed": parsed,
            "active": active,
            "observed": observed,
            "failed": failed,
            "action": action,
            "description": np.zeros(64, dtype=bool),
        }

    def run_check(self, score):
        return audit.verify(
            self.data, self.old, self.readers, self.previous, self.policy, score
        )

    def test_enumerated_counts(self):
        table = audit.counts() / audit.DEN
        np.testing.assert_allclose(table.sum((2, 3, 4)), 1)
        np.testing.assert_allclose(table[:, :, 1].sum((2, 3)), 0.18)
        for i, q in enumerate((0, 0.05, 0.3, 0.5, 1)):
            for j, p in enumerate((0, 0.1, 0.3, 0.5, 1)):
                agree, conflict = table[i, j]
                self.assertAlmostEqual(agree[0, 1] + agree[1, 0], 0.01 + 0.8 * q)
                self.assertAlmostEqual(conflict[0, 1] + conflict[1, 0], 0.18 * p)

    def test_exact_examples(self):
        actions, correct = audit.replay(
            self.data, self.index, self.readers, self.policy
        )
        self.assertTrue(correct.all())
        score = audit.expected(actions, self.index)
        gap = score["rate"][:, :, 1] - score["rate"][:, :, 0]
        for j, noise in enumerate((0, 0.1, 0.3, 0.5, 1)):
            np.testing.assert_allclose(gap[:, j, 0, 0], 0)
            np.testing.assert_allclose(gap[:, j, 0, 2], 0.18 * (1 - 2 * noise))
            np.testing.assert_allclose(gap[:, j, 1, 0], 0.09 * (1 - 2 * noise))
        np.testing.assert_allclose(score["delta"], [[0, 0.18], [0.09, 0.0225]])
        self.assertAlmostEqual(score["leave"][0, 1, 1], 0)
        self.assertAlmostEqual(score["uniqueDelta"][1], -0.36 * 0.75)
        result = self.run_check(score)
        self.assertEqual(result["checked"], 57600)
        self.assertEqual(result["decisions"], 4608)
        self.assertLess(result["maxError"], 1e-12)

    def test_abstain_failure_and_wrong_extraction(self):
        parsed = self.data["example"].copy()
        abstain, fail, wrong = np.flatnonzero(self.index[:, 0] == 0)[:3]
        parsed[abstain] = ("", "")
        parsed[fail, 0] = "invalid"
        parsed[wrong, 1] = "-999"
        for t in (abstain, fail, wrong):
            for display in self.data["prompt"][t]:
                self.extracted[display] = None if t == abstain else tuple(parsed[t])
        self.policy = self.prepare(parsed)
        actions, correct = audit.replay(
            self.data, self.index, self.readers, self.policy
        )
        self.assertEqual(correct.sum(), 61)
        np.testing.assert_array_equal(
            actions[0, ..., abstain], actions[1, ..., abstain]
        )
        np.testing.assert_array_equal(actions[1, ..., fail], 0)
        np.testing.assert_array_equal(actions[1, ..., wrong], -1)
        score = audit.expected(actions, self.index)
        self.assertAlmostEqual(score["rate"][1, 0, 1, 0, 0, fail], 0.86)
        self.assertEqual(self.run_check(score)["failures"], 2)

    def test_tampering(self):
        score = audit.expected(self.policy["action"].astype(int), self.index)
        for key in (
            "active",
            "parsed",
            "description",
            "failed",
            "observed",
            "action",
            "delta",
            "leave",
            "uniqueDelta",
            "rate",
        ):
            a = (self.policy if key in self.policy else score)[key]
            prev = a.flat[0]
            a.flat[0] = (
                "changed"
                if a.dtype.kind == "U"
                else (not prev if a.dtype.kind == "b" else prev + 1)
            )
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.run_check(score)
            a.flat[0] = prev
        self.previous["rate"][2, 1, 0, 0, 1, 7] += 0.01
        with self.assertRaisesRegex(ValueError, "expected"):
            self.run_check(score)

    def test_both_orders(self):
        self.extracted[self.data["prompt"][2, 1]] = None
        with self.assertRaisesRegex(ValueError, "visible"):
            audit.check_extraction(self.data, self.old, self.policy)
