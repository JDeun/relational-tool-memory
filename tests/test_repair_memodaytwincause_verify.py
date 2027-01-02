"""Synthetic twin worlds for the R9041 audit. No saved evaluation inputs."""

import unittest

import numpy as np
from rtm_repair_memodaytwincause_sql import generate
from rtm_repair_memodaytwincause_verify import check


class TwinAuditTest(unittest.TestCase):
    def setUp(self):
        self.worlds = [generate(512, seed, 1, 0) for seed in range(4)]
        old = np.stack([world["old"] for world in self.worlds])
        b = np.stack([world["b"] for world in self.worlds])
        pred = np.repeat(b[:, None], 7, axis=1)
        pred[:, 1:6, :, :, 0] ^= 1
        pred[:, 6] = 0
        self.lock = {"old": old, "report": 1 - old, "pred": pred}
        hits = np.tile([64.0, 56.0, 56.0, 56.0, 56.0, 56.0, 32.0], (4, 1))
        delta = 64 - hits
        self.expected = {
            "hits": hits,
            "delta": delta,
            "ci": np.repeat(delta[..., None], 2, axis=-1),
            "passed": np.ones(4, bool),
            "strong": np.ones(4, bool),
            "ceiling": np.full(4, 32.0),
        }

    def test_twin_bound_and_exact_gates(self):
        # Keep the same one wrong arm, but only for a fraction of the pairs.
        draws = np.random.default_rng(903740).integers(512, size=(4096, 512))
        for r, k, count in ((0, 1, 64), (1, 2, 63), (2, 3, 32), (3, 5, 0)):
            self.lock["pred"][r, k, :, count:, 0] ^= 1
            self.expected["hits"][r, k] = 64 - count / 64
            self.expected["delta"][r, k] = count / 64
            self.expected["ci"][r, k] = np.quantile(
                8 * (draws < count).mean(1), [0.025, 0.975]
            )
        self.expected["passed"][1] = False
        self.expected["strong"][1:] = False
        check(self.lock, self.worlds, self.expected)

    def test_equal_matches_raise_the_ceiling(self):
        self.worlds = [generate(512, seed, 0, 0) for seed in range(4)]
        self.lock["report"] = self.lock["old"].copy()
        self.lock["pred"].fill(0)
        for key in ("ceiling", "hits"):
            self.expected[key].fill(64)
        for key in ("delta", "ci", "passed", "strong"):
            self.expected[key].fill(0)
        check(self.lock, self.worlds, self.expected)

    def test_mismatched_sql(self):
        for key in ("old", "report"):
            bad = self.lock.copy()
            bad[key] = bad[key].copy()
            bad[key][1, 7, 2, 3] ^= 1
            with self.subTest(key=key), self.assertRaises(AssertionError):
                check(bad, self.worlds, self.expected)

    def test_observation_only_must_be_blind(self):
        self.lock["pred"][3, 6, 0, 11, 5] ^= 1
        with self.assertRaises(ValueError):
            check(self.lock, self.worlds, self.expected)

    def test_invalid_binary(self):
        self.lock["pred"][1, 5, 1, 4, 7] = 2
        with self.assertRaises(ValueError):
            check(self.lock, self.worlds, self.expected)

    def test_tampered_ci(self):
        self.expected["ci"][2, 3, 0] += 0.001
        with self.assertRaises(AssertionError):
            check(self.lock, self.worlds, self.expected)
