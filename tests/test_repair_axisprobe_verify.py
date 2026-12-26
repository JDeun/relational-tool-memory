"""Synthetic held-out slope, individual case gates and reliability verification."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_axisprobe_verify as audit
from test_repair_iodelta_verify import capture, fixture


def synthetic(data, seed):
    raw = capture(data, seed)
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(13, 64, 2, 2))
    logits[:8] = raw["logits"]
    logits[10] = logits[1]
    scores = np.empty((13, 64, 3))
    scores[:8] = raw["score"]
    scores[8] = scores[11] = rng.uniform(-1, 1, (64, 3))
    scores[9] = scores[12] = -scores[8]
    scores[10] = scores[1]
    raw.update(
        logits=logits,
        score=scores,
        historyParts=rng.normal(size=(64, 3, 9)),
        historyState=rng.normal(size=(64, 2, 9)),
        legacyAxis=rng.normal(size=(8, 9)),
        individual=rng.uniform(-1, 1, (64, 2)),
    )
    old = {
        "axis": raw["legacyAxis"].copy(),
        "historyParts": raw["historyParts"].copy(),
        "historyState": raw["historyState"].copy(),
    }
    return old, raw


class AxisVerification(unittest.TestCase):
    def setUp(self):
        self.data = fixture()
        self.index = self.data["index"]
        self.group = self.index[:, 0]
        self.train = self.data["calibrationIndex"]
        self.old, self.raw = synthetic(self.data, 68)
        self.h = audit.characters(self.data)

    def read(self, raw):
        return audit.readers(raw, self.train, self.group, *self.h, raw["individual"])

    def test_case_reassignment(self):
        # Identical signals for both variants cancel if just one is reversed.
        _, chars = self.h
        np.testing.assert_allclose(chars[1], -chars[0])
        np.testing.assert_array_equal(chars[2:], 0)
        index = self.data["historyIndex"]
        for t in np.flatnonzero((index[:, 2] == 0) & (index[:, 3] == 1)):
            for j, prompt in enumerate(self.data["history"][t]):
                fields = prompt.split("`")
                fields[3] = "z"
                self.data["history"][t, j] = "`".join(fields)
        updated = audit.characters(self.data)[1]
        self.assertTrue(np.any(abs(updated[2]) > 0.01))
        np.testing.assert_allclose(updated[2], -updated[3], atol=1e-12)

    def test_gate_changes_and_ties(self):
        individual = np.tile([1.0, 0.25], (64, 1))
        pooled = np.tile([1.0, -1.0, -1.0, 1.0], (64, 1)).T
        individual[0] = (0.75, -0.5)
        individual[1] = (1e-12, 0.6)
        pooled[:, 2] = 0
        gate = audit.gates(individual, pooled)
        self.assertFalse(gate[:, 1:3].any())
        np.testing.assert_array_equal(gate[:, 0], [False, False, True, True])
        np.testing.assert_array_equal(gate[:, 3], [True, True, False, False])

    def test_held_out_predictions(self):
        raw = self.raw
        votes, gate, passed, _ = self.read(raw)
        self.assertTrue(passed)
        signs = np.array([1, -1])
        margins = raw["logits"] @ signs @ signs
        a, y = raw["calibrationLogits"] @ signs @ signs
        for g in range(8):
            use = self.train[:, 0] != g
            s = raw["calibrationScore"][1, use, 0]
            slope = (y[use] - a[use]) @ s / (s @ s)
            rows = self.group == g
            for k, (stage, old) in enumerate(((1, 6), (2, 7), (8, 11), (9, 12))):
                score = raw["score"][stage, :, 0]
                expected = np.stack(
                    [
                        margins[stage],
                        margins[old],
                        margins[0] + slope * score,
                        np.where(gate[k], margins[stage], margins[0]),
                        np.where(gate[k], score, margins[0]),
                    ]
                )
                np.testing.assert_array_equal(
                    votes[k, 8:][:, rows], np.sign(expected[:, rows])
                )
        raw["calibrationLogits"][:, self.train[:, 0] == 1] *= -8
        changed = self.read(raw)[0]
        np.testing.assert_array_equal(
            changed[..., self.group == 1], votes[..., self.group == 1]
        )

    def test_primary_correction(self):
        for stage in (3, 4, 5, 10):
            for g in (4, 7):
                _, raw = synthetic(self.data, stage)
                i = np.flatnonzero(self.group == g)[0]
                raw["logits"][stage, i, 0, 0] += 0.005
                self.assertFalse(self.read(raw)[2])
        # A tiny error is within the logit tolerance but flips the raw vote.
        self.raw["logits"][[1, 3, 4, 5, 10], 0] = 0
        self.raw["logits"][10, 0, 0, 0] = -1e-4
        self.assertFalse(self.read(self.raw)[2])

    def test_trust_and_rates(self):
        truth = 1 - 2 * self.index[:, 2]
        choices = np.zeros((2, 4, 13, 64), dtype=np.int8)
        for state in range(4):
            direction = 1 if state in (0, 2) else -1
            choices[:, state, 8] = direction * truth
            choices[:, state, 4] = choices[:, state, 9] = -direction * truth
            if direction == 1:
                choices[:, state, 11] = truth
                choices[:, state, 12] = -truth
        result = audit.expected(choices, self.index, self.data["prompt"])
        np.testing.assert_allclose(
            result["trust"][0, 0], [[0.95, 0.5, 0.05], [0.5] * 3, [0.95, 0.725, 0.5]]
        )
        np.testing.assert_allclose(
            result["trust"][1, 1], [[0.05, 0.5, 0.95], [0.5] * 3, [0.05, 0.275, 0.5]]
        )
        np.testing.assert_allclose(result["trustDelta"], [[0.225, -0.225]] * 2)
        np.testing.assert_allclose(
            result["rate"][1, 1, :, 0, 8, 0], [0.95, 0.86, 0.68, 0.5, 0.05]
        )
        np.testing.assert_allclose(
            result["leave"], np.tile([[0.45, 0.9, 0.45]], (8, 2, 1))
        )
        np.testing.assert_array_equal(result["paired"][:, 8], 1)
        for direct in (10, 12):
            stronger = choices.copy()
            stronger[:, 0, direct] = truth
            check = audit.expected(stronger, self.index, self.data["prompt"])
            np.testing.assert_array_equal(check["delta"][:, 2], 0)

    def test_full_validation(self):
        old2, raw2 = synthetic(self.data, 41)
        old = [self.old, old2]
        captures = [self.raw, raw2]
        fields = [
            np.stack(x) for x in zip(*(self.read(raw) for raw in captures), strict=True)
        ]
        policy = dict(zip(("choice", "gate", "passed"), fields[:3], strict=True))
        score = audit.expected(policy["choice"], self.index, self.data["prompt"])
        physical = self.enterContext(
            patch.object(audit.check, "physical", return_value=np.zeros(8))
        )
        self.enterContext(
            patch.object(
                audit.check,
                "individual",
                side_effect=lambda data, raw: raw["individual"],
            )
        )

        def run():
            return audit.verify(self.data, old, captures, policy, score)

        result = run()
        self.assertEqual(physical.call_count, 2)
        self.assertEqual(result["checked"], 208000)
        self.assertEqual(result["decisions"], 6656)
        self.assertEqual(result["pairs"], 832)
        self.assertEqual(result["gates"], 512)
        for field in (
            "choice",
            "passed",
            "gate",
            "trust",
            "trustDelta",
            "delta",
            "leave",
            "paired",
            "rate",
            "axis",
            "historyParts",
            "historyState",
        ):
            arr = next(bank[field] for bank in (policy, score, old2) if field in bank)
            value = arr.flat[0]
            arr.flat[0] = not value if arr.dtype.kind == "b" else value + 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                run()
            arr.flat[0] = value
