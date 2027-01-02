"""Cross-check the actual policy and independent verifier with synthetic episodes."""

import unittest

import numpy as np
from rtm_repair_memopair_support import table
from rtm_repair_memotimeomit_audit import audit
from rtm_repair_memotimeomit_check import check
from rtm_repair_memotimeomit_policy import decide
from rtm_repair_memotimeomit_score import evaluate


class Omission(unittest.TestCase):
    def test_all_top_record_patterns(self):
        rng = np.random.default_rng(832305)
        n = 256
        sim = rng.random((n, 80))
        states = rng.random((n, 8)).argsort(1)
        obs = np.tile(table(), (n, 10, 1))
        obs[np.arange(n), sim.argmax(1)] = (np.arange(n)[:, None] >> np.arange(8)) & 1
        result = decide(sim, obs, states)
        z = audit(sim, obs, states)
        for k, value in z.items():
            np.testing.assert_array_equal(value, result[k])
        for bit in (0, 1):
            queried = states == z["choice"][:, None]
            np.testing.assert_array_equal(result["actions"][:, bit][queried], bit)
        self.assertTrue((z["tie"] > 1).any())
        self.assertTrue((z["tie"] == 1).any())

    def test_matched_sampling(self):
        rng = np.random.default_rng(832306)
        group = rng.permutation(128) // 8
        truth = rng.integers(2, size=(128, 8))
        reply = rng.integers(2, size=(256, 128))
        exclude = rng.integers(8, size=(256, 128))
        keep = np.arange(8) != exclude[:, :, None]
        actions = truth[None, :, None, :, None] != rng.binomial(
            1, 0.12, size=(256, 128, 2, 8, 4)
        )
        z = evaluate(actions, reply, keep, {"target": truth, "group": group})
        check(actions, reply, keep, truth, group, z)
        np.testing.assert_array_equal(
            z["totals"][[0, 2, 3, 8]], 128 * np.array([1, 28, 56, 1])
        )
