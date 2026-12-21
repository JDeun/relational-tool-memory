"""Synthetic sign reversal, damaged receipt and conditional action tests."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_relayflip_verify as audit
import rtm_repair_relaytest_en as en
import rtm_repair_relaytest_ko as ko
import rtm_repair_relaytest_tools as tools


class RelayFlipVerify(unittest.TestCase):
    def setUp(self):
        queries = np.arange(64).reshape(2, 8, 4).astype(str)
        self.enterContext(patch.object(en, "EN", queries[0]))
        self.enterContext(patch.object(ko, "KO", queries[1]))
        self.enterContext(patch.object(tools, "DESCRIPTIONS", list("abcdefgh")))
        lang, target, version = np.unravel_index(np.arange(64), (2, 8, 4))
        side = (lang + version) % 2
        pair = np.column_stack([target, (target + 1) % 8])
        pair[side == 1] = pair[side == 1, ::-1]
        inputs = np.arange(24).reshape(8, 3).astype(str)
        outputs = np.arange(48).reshape(8, 3, 2).astype(str)
        self.enterContext(
            patch.object(tools, "library", return_value=(inputs.copy(), outputs.copy()))
        )
        trace = np.empty((64, 2, 2, 4), object)
        prompt = np.empty((64, 2), object)
        route = np.empty((64, 2), object)
        for i, order in np.ndindex(64, 2):
            q = ("Request: " if i < 32 else "요청: ") + str(i)
            x, y = (tools.DESCRIPTIONS[j] for j in pair[i, :: 1 - 2 * order])
            prompt[i, order] = (
                f"Option: {x}. State: pending\nOption: {y}. State: pending\n{q}"
            )
            route[i, order] = f"A. {x}\nB. {y}\n{q}"
            off, on = outputs[pair[i, 1 - order], 0]
            trace[i, order] = [[on, on, off, on], [on, on, on, on]]
        self.data = {
            "prompt": prompt,
            "route": route,
            "pair": pair,
            "inputs": inputs,
            "outputs": outputs,
            "trace": trace,
            "receipt": np.tile([-1, 1], (64, 2, 1)),
            "mean": np.ones((2, 2)),
        }
        self.count = np.zeros((2, 4, 4, 2), int)
        self.count[0, 3, 3, 0] = 1
        self.count[1, 0, 3, 1] = 1
        self.count[:, 0, 1, 0] = 1
        self.count[:, 3, 2, 0] = 1
        raw = np.zeros((2, 5, 1024, 3))
        truth = np.tile([[-1, 1], [-1, -1], [1, -1], [1, 1]], (256, 1))
        raw[:, :4, :, :2] = truth
        raw[:, 2, :, :2] *= -1
        sign = np.broadcast_to(truth, (2, 8, 1024, 2)).copy()
        sign[:, 2] *= -1
        sign[:, 5, :, 1] *= -1
        sign[:, 7] = 0
        choice = np.broadcast_to(
            np.array([-1, 1])[:, None, None], (2, 8, 2, 2, 2, 64, 2)
        ).copy()
        choice[:, 2] *= -1
        choice[:, 7] = 0
        rate = np.ones(choice.shape)
        rate[:, 2] = 0
        rate[:, 7] = 0.5
        bit = np.ones((2, 8, 2))
        bit[:, 2] = 0
        bit[:, 5, 1] = 0
        bit[:, 7] = 0.5
        self.policy = {"raw": raw, "sign": sign, "choice": choice}
        self.score = {"rate": rate, "mean": rate.mean((2, 3, 4, 5, 6)), "bit": bit}

    def test_full_replay_and_both_evidence_signs(self):
        result = audit.verify(self.data, self.count, self.policy, self.score)
        self.assertEqual(result["checked"], 16384)
        self.assertEqual(result["signs"], 32768)
        self.assertEqual(result["maxError"], 0.0)

    def test_order_d_and_z_are_distinct(self):
        raw = self.policy["raw"]
        for k, (_, order, d, _, z) in enumerate(np.ndindex(64, 2, 2, 2, 2)):
            raw[:, 0, k] = [2 * order - 1, 2 * d - 1, 2 * z - 1]
        sign, choice, _ = audit.rebuild(raw, np.array([[1.0, -1.0], [1.0, -1.0]]))
        # Full reversal changes only the first two projections; at fixed
        # display both tie and the original role still governs the decision.
        np.testing.assert_array_equal(sign[:, 0], raw[:, 0, :, :2])
        self.assertFalse(sign[:, 4].any())
        self.assertFalse(choice[:, 0].any())
        for order, strong, index in np.ndindex(2, 2, 2):
            d = (2 * index - 1) * (1 if order == strong else -1)
            row = choice[:, 4, order, strong, index]
            np.testing.assert_array_equal(row, np.broadcast_to([-d, d], row.shape))
        self.assertTrue((sign[:, 6] == self.policy["sign"][:, 6]).all())

    def test_exact_projection_and_final_ties(self):
        tiny = self.policy["raw"] * 1e-16
        sign, choice, _ = audit.rebuild(tiny, np.full((2, 2), 1e-12))
        np.testing.assert_array_equal(sign, self.policy["sign"])
        self.assertFalse(choice.any())

    def test_mismatches(self):
        for key in ("sign", "choice", "rate", "mean", "bit"):
            policy, score = self.policy.copy(), self.score.copy()
            target = policy if key in policy else score
            target[key] = target[key].copy()
            target[key].flat[0] = 0
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.verify(self.data, self.count, policy, score)
