"""Synthetic sign and controlled pairing checks for the readback replay."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_canary_en as en
import rtm_repair_canary_ko as ko
import rtm_repair_canary_tools as tools
import rtm_repair_readback_verify as audit


class ReadbackVerify(unittest.TestCase):
    def setUp(self):
        queries = np.arange(64).reshape(2, 8, 4).astype(str)
        self.enterContext(patch.object(en, "EN", queries[0]))
        self.enterContext(patch.object(ko, "KO", queries[1]))
        self.enterContext(patch.object(tools, "DESCRIPTIONS", list("abcdefgh")))
        lang, target, version = np.unravel_index(np.arange(64), (2, 8, 4))
        self.side = (lang + version) % 2
        pair = np.column_stack([target, (target + 3) % 8])
        pair[self.side == 1] = pair[self.side == 1, ::-1]
        prompt = np.empty((64, 2), object)
        route = np.empty((64, 2), object)
        for i, order in np.ndindex(64, 2):
            q = ("Request: " if i < 32 else "요청: ") + str(i)
            x, y = (tools.DESCRIPTIONS[j] for j in pair[i, :: 1 - 2 * order])
            prompt[i, order] = (
                f"Option: {x}. State: pending\nOption: {y}. State: pending\n{q}"
            )
            route[i, order] = f"A. {x}\nB. {y}\n{q}"
        self.data = {"prompt": prompt, "route": route, "pair": pair}

        self.count = np.zeros((2, 4, 4, 2), int)
        self.count[0, 3, 3, 0] = 1
        self.count[1, 0, 3, 1] = 1
        # Current target is (u,u) under L and (u,-u) under E.
        self.count[0, 0, 1, 0] = 1
        self.count[0, 3, 2, 0] = 1
        self.count[1, 1, 1, 0] = 1
        self.count[1, 2, 2, 0] = 1
        choice = np.zeros((2, 8, 2, 2, 2, 64, 2), np.int8)
        rate = np.full(choice.shape, 0.5)
        for s, i in np.ndindex(2, 2):
            u = 2 * i - 1
            choice[:, 0, :, s, i] = u
            choice[:, 1, :, s, i] = np.array([-u, u])
            rate[:, 0:2, :, s, i, :, 0] = 1.0
            rate[:, 0, :, s, i, :, 1] = self.side == s
            rate[:, 1, :, s, i, :, 1] = self.side != s

        decoded = np.empty((2, 1024, 3))
        for n, (i, order, d, sign, z) in enumerate(np.ndindex(64, 2, 2, 2, 2)):
            u = 2 * sign - 1
            v = u * (2 * z - 1)
            r = 1 if self.side[i] == order else -1
            decoded[0, n] = [u, v, r]
            # Each bit is masked by a larger nuisance term, but changing only
            # that bit has a consistent effect even when the sign is wrong.
            decoded[1, n] = [u + 3 * v, -v + 3 * u, 0]
        self.policy = {"choice": choice, "decoded": decoded}
        self.score = {
            "rate": rate,
            "mean": rate.mean((2, 3, 4, 5, 6)),
            "bit": np.array([[1.0, 1.0, 1.0], [0.5, 0.5, 0.5]]),
            "paired": np.array([[1.0, 1.0], [1.0, 0.0]]),
        }

    def test_conditional_pairing_and_latent_replay(self):
        result = audit.verify(self.data, self.count, self.policy, self.score)
        self.assertTrue(result["passed"])
        self.assertEqual(result["checked"], 16384)
        self.assertEqual(result["maxError"], 0.0)

    def test_exact_ties_and_near_zero(self):
        decoded = self.policy["decoded"].copy()
        decoded[0] *= 1e-16
        decoded[1] = 0
        bit, paired = audit.diagnostic(decoded, self.side)
        np.testing.assert_array_equal(bit, [[1, 1, 1], [0.5, 0.5, 0.5]])
        np.testing.assert_array_equal(paired, [[1, 1], [0.5, 0.5]])

    def test_altered_scores(self):
        for key in ("rate", "mean", "bit", "paired"):
            bad = self.score[key].copy()
            bad.flat[-1] += 1e-8
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.verify(
                    self.data, self.count, self.policy, {**self.score, key: bad}
                )

    def test_invalid_diagnostics_and_wrong_candidate(self):
        self.policy["decoded"][0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            audit.diagnostic(self.policy["decoded"], self.side)
        self.data["prompt"][0, 1] = self.data["prompt"][0, 0]
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            audit.verify(self.data, self.count, self.policy, self.score)
