"""Synthetic known-cause experiments and independently calculated rates."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_anchorway_en as en
import rtm_repair_anchorway_ko as ko
import rtm_repair_anchorway_tools as tools
import rtm_repair_anchorway_verify as audit


class AnchorWayVerify(unittest.TestCase):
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
        self.enterContext(
            patch.object(tools, "library", return_value=(inputs.copy(), outputs.copy()))
        )
        prompt = np.empty((64, 2), object)
        route = np.empty((64, 2), object)
        for i, order in np.ndindex(64, 2):
            q = ("Request: " if i < 32 else "요청: ") + str(i)
            x, y = (tools.DESCRIPTIONS[j] for j in pair[i, :: 1 - 2 * order])
            prompt[i, order] = (
                f"Option: {x}. State: pending\nOption: {y}. State: pending\n{q}"
            )
            route[i, order] = f"A. {x}\nB. {y}\n{q}"
        signs = np.ones((8, 2, 2, 2), np.int8)
        signs[:, 0, 1, 1] = signs[:, 1, 0, 1] = -1
        trace = np.empty((8, 2, 2, 2, 4), object)
        for i, path, cause, active in np.ndindex(8, 2, 2, 2):
            off, on = outputs[i, 0]
            edit = off if signs[i, path, cause, active] < 0 else on
            trace[i, path, cause, active] = [on, on, edit, on]
        self.data = {
            "prompt": prompt,
            "route": route,
            "pair": pair,
            "inputs": inputs,
            "outputs": outputs,
            "pathTrace": trace,
            "pathSign": signs,
        }
        self.count = np.zeros((2, 4, 4, 2), int)
        self.count[0, 3, 3, 0] = 7
        self.count[1, 0, 3] = [3, 4]
        # Targets equal (u,u) under L and (u,-u) under E.
        self.count[0, 0, 1, 0] = 1
        self.count[0, 3, 2, 0] = 1
        self.count[1, 1, 1, 0] = 1
        self.count[1, 2, 2, 0] = 1
        choice = np.zeros((2, 13, 3, 2, 2, 2, 64, 2), np.int8)
        for k, strong, u in np.ndindex(3, 2, 2):
            sign = 2 * u - 1
            weak = side != strong
            choice[:, 12, k, :, strong, u] = sign
            choice[:, 1, k, :, strong, u] = sign * np.where(
                weak[:, None], [-1, 1], [1, 1]
            )
            # Primary defers to strong when path unknown or target 0.
            follow = weak & (target != 0) & (k != 1)
            choice[:, 0, k, :, strong, u] = sign * np.where(
                follow[:, None], (k - 1) * np.array([-1, 1]), [1, 1]
            )
        self.policy = {"choice": choice}
        rate = np.full((2, 13, 3, 2, 64), 0.5)
        rate[:, 12] = 0.75
        rate[:, 1, :, 0] = 0.75 + 1 / 7
        rate[:, 1, :, 1] = 0.75 - 1 / 7
        for k, n in enumerate((0, 1, 4)):
            rate[:, 0, k] = 0.75 + (1 - (3 / 7) ** n) / 7 * (target != 0)
        leave = np.full((8, 2), (1 - (3 / 7) ** 4) / 7 * 5 / 6)
        leave[:2] = (1 - (3 / 7) ** 4) / 7
        self.score = {
            "side": side,
            "rate": rate,
            "mean": rate.mean((3, 4)),
            "leave": leave,
        }

    def test_paths_and_known_cause_transfer(self):
        result = audit.verify(self.data, self.count, self.policy, self.score)
        self.assertEqual(result["checked"], 9984)
        self.assertLess(result["maxError"], 1e-13)
        self.assertTrue(result["passed"])

    def test_no_reaction_and_impossible_path(self):
        signs = audit.path_signs(self.data)
        p = audit.activation(self.count)
        mass = audit.anchor_mass(signs, p)
        np.testing.assert_allclose(mass[:, 0, 1], [1, 3 / 7, (3 / 7) ** 4])
        np.testing.assert_array_equal(mass[:, 0], mass[:, 1, ::-1])
        signs[1, 1, 1] = -1
        with self.assertRaises(ValueError):
            audit.anchor_mass(signs, p)

    def test_invalid_activation_or_output(self):
        self.count[1, 0, 3, 0] = 4
        with self.assertRaises(ValueError):
            audit.activation(self.count)
        for key in ("pathSign", "pathTrace", "outputs", "inputs"):
            bad = self.data[key].copy()
            bad.flat[-1] = -1 if key == "pathSign" else "X"
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.path_signs({**self.data, key: bad})

    def test_wrong_scores_and_requested_side(self):
        for key in ("rate", "mean", "leave", "side"):
            altered = self.score[key].copy()
            altered.flat[-1] += 1 if key == "side" else 1e-8
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.verify(
                    self.data, self.count, self.policy, {**self.score, key: altered}
                )
        self.data["route"][0, 1] = self.data["route"][0, 0]
        with self.assertRaises(ValueError):
            audit.requested(self.data)
