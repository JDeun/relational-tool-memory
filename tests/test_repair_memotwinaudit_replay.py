"""Synthetic replay for audited and unaudited noisy inputs. No stored scores."""

import unittest

import numpy as np
import rtm_repair_memotwinaudit_policy as p
from rtm_repair_memotwinaudit_score import evaluate
from rtm_repair_memotwinaudit_verify import verify


class TestAudit(unittest.TestCase):
    def test_clean_and_inverted(self):
        rng = np.random.default_rng(93)
        group = np.arange(128) // 8
        kind = np.arange(128) % 8
        y, bits = p.h.p.simulate(group, kind)
        rules = p.h.table()
        state = p.h.p.states(bits)
        tree = p.h.choices(y)
        i = np.arange(128)
        target = rules[(kind ^ 1)[:, None], state]
        repeat = rules[kind ^ 1, tree["choice"]]
        second = rules[
            (kind ^ 1)[:, None],
            tree["follow"][i[:, None], repeat[:, None] ^ np.arange(2)],
        ]
        z = {
            "group": group,
            "target": target,
            "rule": kind ^ 1,
            "reply": repeat,
            "second": second[:, 0],
        }
        obs = {"repeat": repeat, "new": second}
        gate = {
            **{"tree" + k: v for k, v in tree.items()},
            "states": state,
            "two": rng.random((2, 128, 2, 2, 8)) > 0.5,
        }
        t = {
            "scores": rng.normal(size=(2, 128, 8, 7, 8)),
            "actions": rng.random((2, 128, 2, 8, 13)) > 0.5,
        }
        choices = p.h.stack([p.freeze(gate, t, j) for j in range(2)])
        result = {**obs, **p.h.stack([evaluate(choices, z, obs, j) for j in range(2)])}
        verify(gate, t, z, choices, result)
        eq = np.testing.assert_array_equal
        eq(result["counts"][:, :, 9], [[128, 0]] * 2)
        eq(result["success"][:, :, 0, 2], result["success"][:, :, 1, 2])
        eq(result["success"][:, :, 0, 8], result["success"][:, :, 1, 8])
        choices["actions"][0, 0, 1, 0, 0, 0] ^= True
        with self.assertRaises(AssertionError):
            verify(gate, t, z, choices, result)

    def test_posterior_decision(self):
        y = p.h.table()[:1].copy()
        y[:, 0] ^= 1
        gate = {"tree" + k: a for k, a in p.h.choices(y).items()}
        score = np.zeros((1, 4, 8))
        for bit in (0, 1):
            compatible = gate["treeone"][0, bit]
            allowed = gate["treesupport"][0]
            for offset in [0.0, 0.137, 0.138, 0.3]:
                score[0, 0, allowed & ~compatible] = offset
                prob = np.exp(8 * score[0, 0])
                benefit = 0.25 * prob[allowed & ~compatible].max()
                penalty = 0.75 * prob[compatible].min()
                self.assertEqual(p.choose(score, gate)[0, bit, 0], benefit > penalty)
            score.fill(0)
