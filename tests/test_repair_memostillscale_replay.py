"""Synthetic training-only scale fits, reversed histories and recorded writes."""

import unittest

import numpy as np
import rtm_repair_memostillscale_policy as p
from rtm_repair_memopair_support import table
from rtm_repair_memostillscale_fit import fit
from rtm_repair_memostillscale_score import one
from rtm_repair_memostillscale_verify import replay, verify


def panel():
    rng = np.random.default_rng(9370)
    rules = table()
    states = np.stack([rng.permutation(8) for _ in range(256)])
    choice = rng.integers(8, size=256)
    support = np.tile(np.arange(8) < 4, (256, 1))
    matches = rules[:, choice].T[:, None] == np.arange(2)[None, :, None]
    inside = support[:, None] & matches
    scores = rng.integers(-4, 5, size=(2, 256, 3, 8)) / 10
    scores[:, 0] = 0
    # At state zero the first yes matches rules 0, 2, 4 and 7. The
    # 0.20 gap is exactly on the retain side of the release threshold.
    choice[0] = 0
    inside[0] = support[0] & (rules[:, 0] == np.arange(2)[:, None])
    matches[0] = rules[:, 0] == np.arange(2)[:, None]
    scores[:, 0, 0, 4] = 0.20
    scores[:, 0, 1, 4] = 0.20
    slot = np.empty((2, 256, 2, 3), int)
    for j in range(2):
        for i in range(256):
            for bit in (0, 1):
                within = np.flatnonzero(inside[i, bit])
                outside = np.flatnonzero(matches[i, bit] & ~support[i])
                slot[j, i, bit, :2] = within[
                    np.argsort(-scores[j, i, 0, within], kind="stable")
                ]
                slot[j, i, bit, 2] = outside[scores[j, i, 0, outside].argmax()]
    writes = rules[slot[..., None], states[None, :, None, None, :]].astype(bool)
    # The write can slip even if its chosen rule is correct.
    writes[0] ^= (states == ((choice + 1) % 8)[:, None])[:, None, None, :]
    gate = {
        "states": states,
        "choice": choice,
        "support": support,
        "one": inside,
        "scores": scores,
        "slot": slot,
        "writes": writes,
    }
    target_rule = rng.integers(4, size=256)
    z = {
        "target": rules[target_rule[:, None], states],
        "reply": rules[target_rule, choice],
        "keep": states != choice[:, None],
        "group": rng.permutation(256) % 32,
    }
    return gate, z


def training():
    rng = np.random.default_rng(888)
    groups = rng.permutation(128) % 16
    texts = [f"test {i % 9} 조건 {j % 8}" for i, j in enumerate(groups)]
    return (
        rng.normal(size=(128, 10)).astype(np.float32),
        texts,
        rng.integers(8, size=128),
        groups,
    )


class TestStillScaleReplay(unittest.TestCase):
    def test_selected_rules_at_threshold_and_evidence_tradeoff(self):
        gate, _ = panel()
        scale = np.array([16.0, 8.0, 0.5])
        out = p.decide(gate, 0, scale)
        np.testing.assert_array_equal(out["rule"][0, 0, 1], [4, 0, 0, 4, 0, 4, 0, 0, 0])
        np.testing.assert_array_equal(out["rule"][0, 1, 1], [4, 4, 4, 4, 4, 4, 4, 4, 4])
        for j in range(2):
            actual = p.decide(gate, j, scale)
            rule, actions = replay(gate, j, scale)
            np.testing.assert_array_equal(actual["rule"], rule)
            np.testing.assert_array_equal(actual["actions"], actions)
            np.testing.assert_array_equal(rule[..., 0], rule[..., 5])
            np.testing.assert_array_equal(rule[..., 1], rule[..., 8])

    def test_calibration_and_both_models(self):
        gate, z = panel()
        args = training()
        fitted = fit(*args)
        a = p.stack(
            [{**fitted, **p.decide(gate, j, fitted["scale"])} for j in range(2)]
        )
        score = p.stack([one(a, z, j) for j in range(2)])
        self.assertEqual(score["success"].shape, (2, 256, 2, 9))
        self.assertFalse(score["success"][0, :, :, :5].any())
        np.testing.assert_array_equal(
            score["success"][1, :, :, 0], score["success"][1, :, :, 5]
        )
        for j in range(2):
            result = verify(gate, a, z, score, j, *args)
            np.testing.assert_array_equal(result["scale"], fitted["scale"])
            np.testing.assert_array_equal(result["counts"], score["counts"][j])

    def test_unused_branch_and_fit_tampering(self):
        gate, z = panel()
        args = training()
        fitted = fit(*args)
        a = p.stack([{**fitted, **p.decide(gate, 0, fitted["scale"])}])
        score = p.stack([one(a, z, 0)])
        altered = a["actions"].copy()
        altered[0, 0, 0, 1 - z["reply"][0], 0, 0] ^= True
        bad = dict(a, actions=altered)
        np.testing.assert_array_equal(one(bad, z, 0)["success"], score["success"][0])
        with self.assertRaises(AssertionError):
            verify(gate, bad, z, score, 0, *args)
        for key in ("scale", "oof", "loss"):
            bad = a[key].copy()
            bad.flat[0] += 0.5
            with self.subTest(field=key), self.assertRaises(AssertionError):
                verify(gate, dict(a, **{key: bad}), z, score, 0, *args)
        score["expected"][0, 1] += 0.1
        with self.assertRaises(AssertionError):
            verify(gate, a, z, score, 0, *args)
