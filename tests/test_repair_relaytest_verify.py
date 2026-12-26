"""Synthetic interventions and matched candidate deletions for R6953."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_relaytest_en as en
import rtm_repair_relaytest_ko as ko
import rtm_repair_relaytest_tools as tools
import rtm_repair_relaytest_verify as audit


class RelayTestVerify(unittest.TestCase):
    def setUp(self):
        questions = np.arange(64).reshape(2, 8, 4).astype(str)
        self.enterContext(patch.object(en, "EN", questions[0]))
        self.enterContext(patch.object(ko, "KO", questions[1]))
        self.enterContext(patch.object(tools, "DESCRIPTIONS", list("abcdefgh")))
        lang, target, version = np.unravel_index(np.arange(64), (2, 8, 4))
        side = (lang + version) % 2
        pair = np.column_stack([target, (target + 1) % 8])
        pair[side == 1] = pair[side == 1, ::-1]
        inputs = np.arange(24).reshape(8, 3).astype(str)
        outputs = np.arange(48).reshape(8, 3, 2).astype(str)
        self.library = self.enterContext(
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
        }

        # Current targets are (u,u) under L, (u,-u) under E. The synthetic
        # historical intervention always changes the weak observation under E.
        self.count = np.zeros((2, 4, 4, 2), int)
        self.count[0, 3, 3, 0] = 1
        self.count[1, 0, 3, 1] = 1
        self.count[0, 0, 1, 0] = 1
        self.count[0, 3, 2, 0] = 1
        self.count[1, 1, 1, 0] = 1
        self.count[1, 2, 2, 0] = 1
        choice = np.zeros((2, 13, 2, 2, 2, 64, 2), np.int8)
        rate = np.full(choice.shape, 0.5)
        for strong, u in np.ndindex(2, 2):
            sign = 2 * u - 1
            weak = side != strong
            choice[:, 12, :, strong, u] = sign
            choice[:, 5, :, strong, u] = sign * np.where(weak[:, None], [-1, 1], [1, 1])
            choice[:, 0, :, strong, u] = sign * np.where(
                (weak & (target != 0))[:, None], [-1, 1], [1, 1]
            )
            rate[:, 12, :, strong, u, :, 0] = 1
            rate[:, 12, :, strong, u, :, 1] = ~weak
            rate[:, 5] = 1
            rate[:, 0, :, strong, u, :, 0] = 1
            rate[:, 0, :, strong, u, :, 1] = ~(weak & (target == 0))
        truth = np.empty((1024, 2), int)
        for i, (_, _, _, u, z) in enumerate(np.ndindex(64, 2, 2, 2, 2)):
            truth[i] = [2 * u - 1, (2 * u - 1) * (2 * z - 1)]
        signs = np.zeros((2, 13, 1024, 2), int)
        signs[:, 0] = truth
        signs[1, 5] = truth * [1, -1]
        self.policy = {"choice": choice, "sign": signs}
        bit = np.full((2, 13, 2), 0.5)
        bit[:, 0] = 1
        bit[1, 5] = [1, 0]
        mean = np.full((2, 13), 0.5)
        mean[:, 0] = 1 - 0.25 / 8
        mean[:, 5] = 1
        mean[:, 12] = 0.75
        # Method 5 scores perfectly but is excluded. Removing either 0 or
        # 1 drops every request with target 0 and leaves a perfect primary.
        leave = np.full((8, 2), 0.25 * 5 / 6)
        leave[:2] = 0.25
        self.score = {
            "side": side,
            "version": version,
            "rate": rate,
            "mean": mean,
            "bit": bit,
            "leave": leave,
        }

    def test_all_predictions_and_exclusions(self):
        result = audit.verify(self.data, self.count, self.policy, self.score)
        self.assertTrue(result["passed"])
        self.assertEqual(result["checked"], 26624)
        self.assertLess(result["maxError"], 1e-12)
        self.library.assert_called_once_with()

    def test_changed_library_or_trace(self):
        for key in ("inputs", "outputs", "trace", "receipt"):
            item = self.data[key].copy()
            item.flat[0] = 1 if key == "receipt" else "X"
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.check_library({**self.data, key: item})

    def test_wrong_order_or_invalid_sign(self):
        for key in ("prompt", "route"):
            item = self.data[key].copy()
            item[0, 1] = item[0, 0]
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.requested({**self.data, key: item})
        self.policy["sign"].flat[-1] = 2
        with self.assertRaises(ValueError):
            audit.accuracy(self.policy["sign"])

    def test_detection_of_changed_results(self):
        for key in ("side", "version", "rate", "mean", "bit", "leave"):
            changed = self.score[key].copy()
            changed.flat[-1] += 1 if key in ("side", "version") else 1e-8
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.verify(
                    self.data, self.count, self.policy, {**self.score, key: changed}
                )
