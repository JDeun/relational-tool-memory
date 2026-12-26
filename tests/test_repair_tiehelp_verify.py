"""Synthetic panels for R7107, with no saved requests or captures."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_tagbank_direct as direct
import rtm_repair_tiehelp_policy as policy
import rtm_repair_tiehelp_score as scorer
import rtm_repair_tiehelp_verify as check


def _prompts(pairs):
    return np.array(
        [
            [f"{a}\n{b}\n`{x}` to `{y}`\n?" for a, b in (("A", "B"), ("B", "A"))]
            for x, y in pairs
        ]
    )


def _panel(name):
    new = name == "new"
    rng = np.random.default_rng(710701 + int(new))
    hidx = np.array(list(np.ndindex(8, 2, 2, 2)))
    signs = 1 - 2 * hidx[:, 2]
    history = []
    for g, lang, side, v in hidx:
        x = f"x{g}{lang}{v}"
        reverse = g == 1 and v == 1
        history.append([x, x if side == reverse else "Z" + x])
    history = np.array(history)
    index = rng.permutation(np.array(list(np.ndindex(8, 2, 2, 4 if new else 8))))
    live = []
    for g, lang, side, v in index:
        x = f"z{v}{g}{lang}"
        live.append([x, (x, "Z" + x, "?", x[::-1])[v % 4]])
    live = np.array(live)
    data = {
        "index": index[:, :3] if new else index,
        "historyIndex": hidx,
        "receipt": signs,
        "historyExample": history if new else None,
        "example": live if new else None,
    }
    fixed = {
        "choice": rng.integers(-1, 2, (2, 6, 11, 128) if new else (2, 4, 15, 256)),
        "passed": np.array([True, new]),
    }
    if new:
        consensus = direct.scores(history, live, index[:, :2], signs)[-1]
        fixed["choice"][:, 0, 7] = np.sign(consensus)
        fixed["shared"] = rng.integers(-1, 2, (2, 128))
    else:
        data.update(history=_prompts(history), prompt=_prompts(live))
    return data, fixed


class TieHelp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.new, cls.old = _panel("new"), _panel("old")
        cls.policy = {}
        cls.outcomes = {}
        for name, (data, frozen) in (("new", cls.new), ("old", cls.old)):
            plan = policy.prepare(name, data, frozen)
            cls.policy.update(plan)
            cls.outcomes.update(scorer.evaluate(name, plan, data["index"]))

    def test_check_both_panels(self):
        result = check.verify(*self.new, *self.old, self.policy, self.outcomes)
        self.assertEqual(result["checked"], 4 * (128 * 13 + 256 * 21))
        self.assertLessEqual(result["maxError"], 1e-12)
        self.assertFalse(result["passed"])
        for name in ("new", "old"):
            # The edited input at group 1 reverses one historical variant.
            w = self.policy[name + "Weight"]
            np.testing.assert_array_equal(w[0], 4)
            np.testing.assert_array_equal(w[2], 0)

    def test_literal_order_and_nonleakage(self):
        pair = np.array([["U+00E9", "U+0065 U+0301"]])
        prompt = _prompts(pair)
        np.testing.assert_array_equal(check.literals(prompt), pair)
        prompt[0, 1] = prompt[0, 1].replace("0065", "0066")
        with self.assertRaises(ValueError):
            check.literals(prompt)
        data, _ = self.old
        idx = data["index"].copy()
        idx[:, 2] ^= 1
        values, w = check.text_scores("old", {**data, "index": idx})
        np.testing.assert_allclose(values, self.policy["oldText"], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(w, self.policy["oldWeight"])

    def test_gate_thresholds_and_reader_indices(self):
        for name, (data, fixed) in (("new", self.new), ("old", self.old)):
            n = len(data["index"])
            scores = np.zeros((4, n))
            scores[:, 0] = [1e-12, -1e-12, 0.3, -0.7]
            scores[:, 1] = [2e-12, 0, -0.3, 0.2]
            scores[:, 2] = [-1, -1, 0, 0]
            weights = np.tile([1, 4, 2, 0], (16, 1))
            gates, choices = check.decisions(
                name, data["index"], fixed, scores, weights
            )
            np.testing.assert_array_equal(gates[:, :3], [[1, 0, 0], [1, 1, 0]])
            np.testing.assert_array_equal(choices[0, :, :, 1], 1)
            np.testing.assert_array_equal(choices[..., 2], -1)
            np.testing.assert_array_equal(choices[0, 0, 4:10, 0], [0, 0, 1, -1, -1, 1])
            key = 2 if name == "new" else 9
            np.testing.assert_array_equal(
                choices[1, :, 1, 1], fixed["choice"][:, 0, key, 1]
            )
            expected = policy.selective(
                name, scores, weights, data["index"][:, :2], fixed
            )
            np.testing.assert_array_equal(choices, expected[1])

    def test_gaps_omit_other_internal_writes(self):
        index = self.new[0]["index"]
        truth = 1 - 2 * index[:, 2]
        choice = np.zeros((2, 2, 13, len(index)), dtype=int)
        choice[:, :, 1] = truth * (index[:, 0] != 2)
        choice[:, :, 2] = -truth
        choice[:, :, 3] = truth
        choice[:, :, -1] = truth * (index[:, 0] == 2)
        got = check.outcomes(index, choice)
        np.testing.assert_allclose(got["Delta"][0, 0], [0.4375, 0.9375, 0.375])
        np.testing.assert_allclose(got["Leave"][2, 0, 0], [0.5, 1.0, 0.5])

    def test_tampered_plans_and_outcomes(self):
        def stored(name, data):
            return self.policy[name + "Text"], self.policy[name + "Weight"]

        with patch.object(check, "text_scores", side_effect=stored):
            for name in (
                "oldText",
                "newWeight",
                "oldChoice",
                "newGate",
                "oldHit",
                "newDelta",
                "oldLeave",
            ):
                plan, score = self.policy.copy(), self.outcomes.copy()
                record = plan if name in plan else score
                wrong = record[name].copy()
                if wrong.dtype.kind == "b":
                    wrong.flat[0] = not wrong.flat[0]
                else:
                    wrong.flat[0] += 1
                record[name] = wrong
                with self.subTest(name=name), self.assertRaises(ValueError):
                    check.verify(*self.new, *self.old, plan, score)
