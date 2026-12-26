"""Synthetic one-pass slot requests and independent sign-law checks."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_slotread_queries as queries
import rtm_repair_slotread_tools as tools
import rtm_repair_slotread_verify as audit


class SlotReadVerify(unittest.TestCase):
    def setUp(self):
        questions = np.arange(48).reshape(2, 8, 3).astype(str)
        self.enterContext(patch.object(queries, "EN", questions[0]))
        self.enterContext(patch.object(queries, "KO", questions[1]))
        self.enterContext(patch.object(tools, "DESCRIPTIONS", list("abcdefgh")))

        self.side = np.arange(48) % 2
        self.target = np.arange(48) % 8
        pair = np.stack([self.target, (self.target + 1) % 8], axis=-1)
        pair[1::2] = pair[1::2, ::-1]
        prompt = np.full((96, 2), "train", object)
        route = np.empty((48, 2), object)
        for i, t in enumerate(self.target):
            lang, version = divmod(i // 8, 3)
            ask = ("Request: ", "요청: ")[lang] + questions[lang, t, version]
            for j, (a, b) in enumerate((pair[i], pair[i, ::-1])):
                x, y = tools.DESCRIPTIONS[a], tools.DESCRIPTIONS[b]
                prompt[i + 48, j] = (
                    f"Option: {x}. State: pending\nOption: {y}. State: pending\n{ask}"
                )
                route[i, j] = f"A. {x}\nB. {y}\n{ask}"
        self.data = {
            "prompt": prompt,
            "route": route,
            "pair": pair,
            "flip": np.zeros((17, 21)),
            "outputs": np.tile(["off", "on"], (8, 3, 1)),
        }
        labels = np.array([[-1, -1, 1, 1], [-1, 1, -1, 1]])
        choice = np.zeros((2, 10, 2, 2, 48, 4), dtype=np.int8)
        choice[:, 6] = labels[:, None, :]
        # Model 0 reads the right slot on both displays except tool 0.
        # Model 1 reads the right slot only on the second display.
        choice[0, 0] = labels[self.side] * (self.target != 0)[:, None]
        choice[1, 0, 1] = labels[self.side]
        self.policy = {"choice": choice}

    def score(self):
        rates = np.full((2, 10, 2, 3, 4, 48), 0.5)
        rates[:, 6] = 0.65
        gain = np.array([0.2125, 0.2125, 0.0875, 0.2125])[:, None]
        rates[:, 9] += gain
        rates[0, 0] += gain * (self.target != 0)
        rates[1, 0, 1] += gain
        mean = rates[:, :, :, :, 0].mean((2, 3, 4))
        # Dropping 0 or 1 removes all requests with target 0.
        leave = np.tile([0.5 + 0.2125 * 5 / 6 - 0.65, 0.5 + 0.2125 / 2 - 0.65], (8, 1))
        leave[:2, 0] = 0.7125 - 0.65
        return {"side": self.side.copy(), "rate": rates, "mean": mean, "leave": leave}

    def test_recover_both_orders_and_delete_distractors(self):
        result = audit.verify(self.data, self.policy, self.score())
        self.assertTrue(result["passed"])
        self.assertEqual(result["checked"], 23040)
        self.assertLess(result["maxError"], 1e-12)
        self.assertFalse(self.policy["choice"][:, 9].any())

    def test_mismatched_query_or_route(self):
        for key, i in (("prompt", 48), ("route", 0)):
            with self.subTest(key=key):
                values = self.data[key].copy()
                values[i, 1] = values[i, 0]
                with self.assertRaises(ValueError):
                    audit.requested({**self.data, key: values})
        self.data["prompt"][48] = self.data["prompt"][56]
        self.data["route"][0] = self.data["route"][8]
        with self.assertRaisesRegex(ValueError, "repeated"):
            audit.requested(self.data)

    def test_detect_score_changes(self):
        for key in ("side", "rate", "mean", "leave"):
            with self.subTest(key=key):
                score = self.score()
                score[key].flat[0] += 1 if key == "side" else 1e-8
                with self.assertRaises(ValueError):
                    audit.verify(self.data, self.policy, score)

    def test_invalid_response_and_control(self):
        for method in (6, 9):
            with self.subTest(method=method):
                choice = self.policy["choice"].copy()
                choice[0, method, 0, 0, 0, 0] = 1
                with self.assertRaises(ValueError):
                    audit.verify(self.data, {"choice": choice}, self.score())
        self.data["outputs"][0, 0] = ["off", "off"]
        with self.assertRaisesRegex(ValueError, "Non-identifying"):
            audit.verify(self.data, self.policy, self.score())
