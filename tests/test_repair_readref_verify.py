"""Synthetic matched-reference and reversed-display checks."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_canary_en as en
import rtm_repair_canary_ko as ko
import rtm_repair_canary_tools as tools
import rtm_repair_readref_verify as audit


class ReadRefVerify(unittest.TestCase):
    def setUp(self):
        questions = np.arange(64).reshape(2, 8, 4).astype(str)
        self.enterContext(patch.object(en, "EN", questions[0]))
        self.enterContext(patch.object(ko, "KO", questions[1]))
        self.enterContext(patch.object(tools, "DESCRIPTIONS", list("abcdefgh")))
        lang, target, version = np.unravel_index(np.arange(64), (2, 8, 4))
        side = (lang + version) % 2
        pair = np.column_stack([target, (target + 1) % 8])
        pair[side == 1] = pair[side == 1, ::-1]
        prompt = np.empty((64, 2), object)
        route = np.empty((64, 2), object)
        for i, order in np.ndindex(64, 2):
            q = ("Request: " if i < 32 else "요청: ") + str(i)
            x, y = (tools.DESCRIPTIONS[j] for j in pair[i, :: 1 - 2 * order])
            prompt[i, order] = (
                f"Option: {x}. State: pending\nOption: {y}. State: pending\n{q}"
            )
            route[i, order] = f"A. {x}\nB. {y}\n{q}"
        self.data = {
            "prompt": prompt,
            "route": route,
            "pair": pair,
            "mean": np.ones((2, 2)),
        }
        self.count = np.zeros((2, 4, 4, 2), int)
        self.count[0, 3, 3, 0] = 1
        self.count[1, 0, 3, 1] = 1
        self.count[:, 0, 1, 0] = 1
        self.count[:, 3, 2, 0] = 1
        raw = np.zeros((2, 3, 1024, 3))
        truth = np.tile([[-1, 1], [-1, -1], [1, -1], [1, 1]], (256, 1))
        raw[:, 0, :, :2] = truth
        sign = np.broadcast_to(truth, (2, 9, 1024, 2)).copy()
        sign[:, 1] = 0
        sign[:, 2, :, 1] *= -1
        choice = np.broadcast_to(
            np.array([-1, 1])[:, None, None], (2, 9, 2, 2, 2, 64, 2)
        ).copy()
        choice[:, 1] = 0
        rate = np.ones(choice.shape)
        rate[:, 1] = 0.5
        bit = np.ones((2, 9, 2))
        bit[:, 1] = 0.5
        bit[:, 2, 1] = 0
        self.policy = {"raw": raw, "sign": sign, "choice": choice}
        self.score = {"rate": rate, "mean": rate.mean((2, 3, 4, 5, 6)), "bit": bit}

    def test_readback_and_latent_counts(self):
        checked = audit.verify(self.data, self.count, self.policy, self.score)
        self.assertEqual(checked["checked"], 18432)
        self.assertEqual(checked["signs"], 36864)
        self.assertEqual(checked["maxError"], 0.0)

    def test_previous_ticket_wrap_and_reversed_displays(self):
        raw = self.policy["raw"]
        raw[:, 1, -16:, :2] = 4.0
        raw[:, 1, :8, 2] = 2.0
        raw[:, 1, 8:16, 2] = -2.0
        raw[:, 2, :16, 2] = 0.75
        raw[:, 0, :4, 2] = 2.0
        raw[:, 0, 4:8, 2] = -2.0
        # u cancels, so an off reference that differs only by display
        # order gives a signed choice determined by d times display parity.
        sign, choice, _ = audit.rebuild(raw, np.array([[1.0, -1.0], [1.0, -1.0]]))
        self.assertTrue((sign[:, 4, :16] == -1).all())
        np.testing.assert_array_equal(
            sign[:, 4, 16:32], self.policy["sign"][:, 4, 16:32]
        )
        self.assertFalse(choice[:, 7].any())
        for order, strong, index in np.ndindex(2, 2, 2):
            u = 2 * index - 1
            expected = u if strong == 0 else -u
            self.assertTrue((choice[:, 6, order, strong, index, 0] == expected).all())
            self.assertTrue((choice[:, 8, order, strong, index, 0] == -1).all())

    def test_exact_sign_and_final_threshold(self):
        raw = self.policy["raw"] * 1e-16
        sign, choice, _ = audit.rebuild(raw, np.full((2, 2), 1e-12))
        np.testing.assert_array_equal(sign, self.policy["sign"])
        self.assertFalse(choice.any())

    def test_detect_changed_forecasts_and_rates(self):
        for key in ("choice", "sign", "rate", "mean", "bit"):
            policy, score = self.policy.copy(), self.score.copy()
            src = policy if key in policy else score
            src[key] = src[key].copy()
            src[key].flat[-1] = 0
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.verify(self.data, self.count, policy, score)
