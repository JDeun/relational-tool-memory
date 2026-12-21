"""Synthetic cache interventions with a hand-computed optimal informed answer."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_canary_en as en
import rtm_repair_canary_ko as ko
import rtm_repair_canary_tools as tools
import rtm_repair_canary_verify as audit


class CanaryVerify(unittest.TestCase):
    def setUp(self):
        questions = np.arange(64).reshape(2, 8, 4).astype(str)
        self.enterContext(patch.object(en, "EN", questions[0]))
        self.enterContext(patch.object(ko, "KO", questions[1]))
        self.enterContext(patch.object(tools, "DESCRIPTIONS", list("abcdefgh")))
        lang, target, version = np.unravel_index(np.arange(64), (2, 8, 4))
        side = (lang + version) % 2
        pair = np.column_stack([target, (target + 1) % 8])
        pair[side == 1] = pair[side == 1, ::-1]
        output = np.arange(48).reshape(8, 3, 2).astype(str)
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
            off, on = output[pair[i, 1 - order], 0]
            trace[i, order] = [[on, on, off, on], [on, on, on, on]]
        self.data = {
            "prompt": prompt,
            "route": route,
            "pair": pair,
            "outputs": output,
            "trace": trace,
        }

        # L always has both targets equal to u. Under E the weak target is -u
        # and half of the old agreements leak. Thus a weak request follows u*z.
        self.count = np.zeros((2, 4, 4, 2), int)
        self.count[0, 3, 3, 0] = 1
        self.count[1, 0, 3, :] = 1
        self.count[0, 0, 1, 0] = 1
        self.count[0, 3, 2, 0] = 1
        self.count[1, 1, 1, 0] = 1
        self.count[1, 2, 2, 0] = 1
        choice = np.zeros(audit.PANEL, np.int8)
        rate = np.full(audit.PANEL, 0.5)
        for strong, u in np.ndindex(2, 2):
            sign = 2 * u - 1
            weak = side != strong
            choice[:, 9, :, strong, u] = sign
            choice[:, 0, :, strong, u] = sign * np.where(
                (weak & (target != 0))[:, None], [-1, 1], [1, 1]
            )
            rate[:, 9, :, strong, u, :, 0] = 1
            rate[:, 9, :, strong, u, :, 1] = 1 - weak.astype(float)
            rate[:, 12, :, strong, u, :, 0] = 1
            rate[:, 12, :, strong, u, :, 1] = 1 - 0.5 * weak
            rate[:, 0, :, strong, u, :, 0] = 1
            rate[:, 0, :, strong, u, :, 1] = 1 - weak * np.where(target == 0, 1.0, 0.5)
        self.policy = {"choice": choice}
        mean = np.full((2, 13), 0.5)
        mean[:, 9] = 0.75
        mean[:, 12] = 0.875
        mean[:, 0] = 0.75 + 0.125 * 7 / 8
        leave = np.full((8, 2), 0.125 * 5 / 6)
        leave[:2] = 0.125
        self.score = {
            "rate": rate,
            "mean": mean,
            "leave": leave,
            "side": side,
            "version": version,
        }

    def test_two_actual_sign_frames_and_both_assignments(self):
        result = audit.verify(self.data, self.count, self.policy, self.score)
        self.assertTrue(result["passed"])
        self.assertEqual(result["checked"], 26624)
        self.assertLess(result["maxError"], 1e-12)
        self.assertFalse(self.policy["choice"][:, 12].any())

    def test_trace_validates_every_stage(self):
        for i in range(4):
            trace = self.data["trace"].copy()
            trace[-1, 1, 0, i] = "wrong"
            with self.subTest(stage=i), self.assertRaises(ValueError):
                audit.check_trace({**self.data, "trace": trace})

    def test_display_order_or_label_corruption(self):
        for key in ("prompt", "route"):
            a = self.data[key].copy()
            a[0, 1] = a[0, 0]
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.requested({**self.data, key: a})
        for key in ("side", "version", "rate", "mean", "leave"):
            changed = self.score[key].copy()
            changed.flat[0] += 1 if key in ("side", "version") else 1e-8
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.verify(
                    self.data, self.count, self.policy, {**self.score, key: changed}
                )

    def test_invalid_condition_or_oracle(self):
        self.policy["choice"][1, 12, 0, 0, 0, 0, 0] = 1
        with self.assertRaises(ValueError):
            audit.verify(self.data, self.count, self.policy, self.score)
        self.count[1, :, 2, :] = 0
        with self.assertRaises(ValueError):
            audit.episodes(self.count)
