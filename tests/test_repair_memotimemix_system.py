"""Synthetic integration of independent questions, mixed bounds and true labels."""

import unittest

import numpy as np
from rtm_repair_memopair_support import table
from rtm_repair_memotimecross_detail import geometry
from rtm_repair_memotimehedge_audit import audit
from rtm_repair_memotimehedge_check import check as pure_check
from rtm_repair_memotimehedge_policy import PAIRS, decide, reward, schedule
from rtm_repair_memotimehedge_score import evaluate
from rtm_repair_memotimemix_check import check as mix_check
from rtm_repair_memotimemix_opt import mix
from rtm_repair_memotimemix_verify import objective


class Integration(unittest.TestCase):
    def test_radius(self):
        eq = np.testing.assert_array_equal
        val = geometry()
        eq(val[2], [32, 192, 0])
        eq(val[3], [0, 256, 192])
        # Complementing every bit preserves the number of nearest rules,
        # but a unique wrong rule need not be the complement of the original.
        eq(val[:, 1], val[::-1, 1])
        rules = [15, 240, 51, 204, 85, 170, 102, 153]
        expected = np.zeros((9, 3), int)
        for source in rules:
            for mask in range(256):
                damaged = source ^ mask
                distance = {rule: (damaged ^ rule).bit_count() for rule in rules}
                nearest = [
                    r for r, v in distance.items() if v == min(distance.values())
                ]
                status = 1 if len(nearest) > 1 else 2 * int(nearest[0] != source)
                expected[mask.bit_count(), status] += 1
        eq(val, expected)
        eq(val.sum(), 8 * 256)
        eq(table().sum(1), 4)

    def test_pairs(self):
        rng = np.random.default_rng(833101)
        sim = rng.uniform(-1, 1, (128, 80))
        history = rng.integers(2, size=(128, 80, 8))
        x = decide(reward(sim, history))
        z = audit(sim, history)
        for key, value in z.items():
            np.testing.assert_allclose(x[key], value, rtol=0, atol=1e-12)
        state, pair = schedule(np.arange(28))
        np.testing.assert_array_equal(np.sort(pair, axis=-1), PAIRS)
        for k in (0, 1):
            np.testing.assert_array_equal(table()[pair[:, k], state], k)
        h = mix(x["reward"])
        self.assertTrue((h["value"] >= x["guarantee"][:, 0] - 2e-12).all())
        err = objective(
            x["reward"][None], h["arms"][None], h["weight"][None], h["value"][None]
        )
        self.assertLess(err, 1e-10)
        with self.assertRaises(AssertionError):
            objective(
                x["reward"][None],
                h["arms"][None],
                h["weight"][None],
                h["value"][None] + 0.1,
            )

    def test_expected_score(self):
        rng = np.random.default_rng(833102)
        g = rng.permutation(128) % 16
        pure = rng.random((256, 128, 6)) < 0.6
        expected = np.concatenate([rng.random((256, 128, 1)), pure], axis=-1)
        pure_check(pure, g, evaluate(pure, g, 832604))
        mix_check(expected, g, evaluate(expected, g, 832904))
