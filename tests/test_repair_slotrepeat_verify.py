"""Synthetic paired requests with known raw and corrected decision rates."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_slotrepeat_en as en
import rtm_repair_slotrepeat_ko as ko
import rtm_repair_slotrepeat_tools as tools
import rtm_repair_slotrepeat_verify as audit


class SlotRepeatVerify(unittest.TestCase):
    def setUp(self):
        questions = np.arange(64).reshape(2, 8, 4).astype(str)
        self.enterContext(patch.object(en, "EN", questions[0]))
        self.enterContext(patch.object(ko, "KO", questions[1]))
        self.enterContext(patch.object(tools, "DESCRIPTIONS", list("abcdefgh")))
        lang, target, version = np.unravel_index(np.arange(64), (2, 8, 4))
        side = (lang + version) % 2
        pair = np.column_stack([target, (target + 1 + version % 2) % 8])
        pair[side == 1] = pair[side == 1, ::-1]
        self.data = {
            "pair": pair,
            "prompt": np.empty((64, 2), object),
            "route": np.empty((64, 2), object),
            "outputs": np.arange(48).reshape(8, 3, 2),
            "flip": np.zeros((17, 21)),
        }
        for i in range(64):
            self.display(i)
        signs = audit.moments.SIGNS.astype(np.int8)
        choice = np.zeros(audit.BASE, np.int8)
        choice[:, 6] = signs.T[:, None, :]
        choice[0, 0, 1] = signs[:, side].T
        gated = np.ones(audit.GATED, np.int8)
        for k, row in enumerate(signs):
            gated[1, 4, 1, 0, :, k] = row[side]
        self.policy = {"choice": choice, "gated": gated}

        base = np.full((2, 10, 2, 3, 4, 64), 0.5)
        base[:, 6] = 0.65
        base[:, 9] = np.array([0.7125, 0.7125, 0.5875, 0.7125])[:, None]
        base[0, 0, 1] = base[0, 9, 1]
        rate = np.full((2, 5, 2, 2, 3, 3, 64), 0.5)
        rate[1, 4, 1, 0] = np.array([0.7125, 0.5875, 0.7125])[:, None]
        self.score = {"side": side, "version": version, "base": base, "rate": rate}

    def display(self, i):
        query = ("Request: " if i < 32 else "요청: ") + str(i)
        for order in (0, 1):
            x, y = (
                tools.DESCRIPTIONS[j] for j in self.data["pair"][i, :: 1 - 2 * order]
            )
            self.data["prompt"][i, order] = (
                f"Option: {x}. State: pending\nOption: {y}. State: pending\n{query}"
            )
            self.data["route"][i, order] = f"A. {x}\nB. {y}\n{query}"

    def test_both_replays(self):
        result = audit.verify(self.data, self.policy, self.score)
        self.assertTrue(result["passed"])
        self.assertLess(result["maxError"], 1e-12)
        self.assertEqual(result["checked"], 53760)
        self.assertFalse(self.policy["choice"][:, 9].any())

    def test_distractor_or_display_change(self):
        for key in ("prompt", "route"):
            copy = self.data[key].copy()
            copy[1, 1] = copy[1, 0]
            with self.assertRaises(ValueError):
                audit.requested({**self.data, key: copy})
        self.data["pair"][2, 1] = 5
        self.display(2)
        with self.assertRaisesRegex(ValueError, "distractors"):
            audit.requested(self.data)

    def test_changed_version_or_rates(self):
        for key in ("side", "version", "base", "rate"):
            changed = self.score[key].copy()
            changed.flat[-1] += 1 if key in ("side", "version") else 1e-8
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.verify(self.data, self.policy, {**self.score, key: changed})

    def test_malformed_forecasts(self):
        for key in ("choice", "gated"):
            copy = self.policy[key].copy()
            copy.flat[-1] = 1 if key == "choice" else 0
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.verify(self.data, {**self.policy, key: copy}, self.score)
        self.data["outputs"][1, 2] = [2, 2]
        with self.assertRaisesRegex(ValueError, "Non-identifying"):
            audit.verify(self.data, self.policy, self.score)
