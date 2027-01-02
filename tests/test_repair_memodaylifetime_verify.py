"""Synthetic tests for serial cache lifetime and shuffled answer replay."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaylifetime_policy as policy
import rtm_repair_memodaylifetime_score as scoring
import rtm_repair_memodaylifetime_verify as verify


def panel():
    rng = np.random.default_rng(115)
    obs = {
        "questions": np.full(64, "task?"),
        "reports": np.full((64, 4, 2), "message"),
        "display": rng.integers(2, size=(64, 4)),
    }
    source = rng.integers(2, size=64)
    reports = np.stack(
        [rng.permutation([[0, 1], [1, 1], [1, 0], [0, 0]]) for _ in source]
    )
    truth = {
        "source": source,
        "truth": reports,
        "target": reports[np.arange(64), :, source],
    }
    sequence = np.random.default_rng(886001)
    order = np.random.default_rng(886002)
    ep = {
        "choice": source ^ (np.arange(64) % 8 == 1),
        "sequence": np.stack([sequence.permutation(4) for _ in source]),
        "order": np.stack([order.permutation(6) for _ in range(8)]),
    }
    return obs, ep, truth


def example(ep, truth):
    shape = (6, 64, 4)
    execution = np.take_along_axis(truth["target"], ep["sequence"], axis=1)
    scores = np.zeros((*shape, 2, 2), dtype=np.float32)
    scores[..., 0] = 7
    scores[1:, :, :, 1, 1] = execution * 2 - 1
    lock = policy.policy(scores)
    tokens = np.full(shape, 200, dtype=np.int64)
    tokens[0] = 50
    prefixes = 22 + np.arange(64)[:, None]
    tokens[2:5, :, 1:] -= prefixes
    tokens[5] += prefixes
    forwards = np.ones(shape, dtype=np.int64)
    forwards[1] = 2
    forwards[2:5, :, 0] = 2
    cache = np.full(shape, 1024, dtype=np.int64)
    cache[[0, 5]] = 0
    wall = np.full(shape, 10.0)
    wall[2, :, 0] = 9.5
    wall[2, :, 1:] = 7.5
    wall[5] = 8
    mj = np.tile([100, 1100], (6, 8, 1))
    mj[2, :, 1] = 950
    return {
        "scores": scores,
        "pred": lock["pred"].copy(),
        "sequence": ep["sequence"].copy(),
        "order": ep["order"].copy(),
        "tokens": tokens,
        "forwards": forwards,
        "cacheBytes": cache,
        "storageBytes": 2 * cache,
        "peakExtra": np.full(shape, 4000),
        "baseBytes": np.full(shape, 9000),
        "reserved": np.full(shape, 15000),
        "wallMs": wall,
        "cpuMs": wall / 4,
        "mJ": mj,
    }, lock


class LifetimeVerifyTest(unittest.TestCase):
    def setUp(self):
        self.obs, self.ep, self.truth = panel()
        self.raw, self.lock = example(self.ep, self.truth)

    def audit(self):
        return verify.audit(self.raw, self.ep, self.lock, self.truth)

    def test_full_archive_replay_and_wrong_interval(self):
        self.raw["wallMs"][2, :, 1] += np.linspace(-1, 0.5, 64)
        lock = {k: np.stack([v, v]) for k, v in self.lock.items()}
        score = scoring.summarize([self.raw] * 2, self.ep, lock, self.truth)
        snapshots = dict(
            enumerate([self.obs, self.ep, self.raw, self.raw, lock, score], 8860)
        )
        old = {8853: self.obs, 8854: self.ep}
        with (
            patch.object(verify.data, "read", side_effect=snapshots.__getitem__),
            patch.object(verify.data, "labels", return_value=self.truth),
            patch.object(verify.data, "PINS", {k: str(k) for k in snapshots | old}),
            patch.object(verify.prior, "read", side_effect=old.__getitem__),
        ):
            meta, result = verify.report()
            self.assertEqual(meta["run"], 8866)
            np.testing.assert_array_equal(result["reproduced"], True)
            score["ci"][0, 0] += 1e-4
            with self.assertRaisesRegex(AssertionError, "ci"):
                verify.report()

    def test_inclusive_thresholds_and_execution_order(self):
        row = self.audit()
        for key in ("passed", "directWin", "fusedPass"):
            self.assertTrue(row[key])
        self.assertEqual(row["hits"][2], 256)
        self.assertEqual(row["fidelity"][2], 240)
        self.assertEqual(row["hits"][0], 128)
        np.testing.assert_allclose(row["wallQuantile"][2, :, 0], [9.5, 7.5, 7.5])
        np.testing.assert_allclose(
            row["cumulativeMs"][2], np.array([9.5, 17, 24.5, 32]) * 64
        )
        self.raw["mJ"][2, 0, 1] += 1
        self.assertFalse(self.audit()["passed"])

    def test_zero_hits_and_missing_counters(self):
        self.raw["mJ"][1, 4] = [-1, -1]
        result = self.audit()
        self.assertFalse(result["passed"])
        self.assertTrue(result["directWin"])
        self.assertEqual(result["energyJ"][1], -1)
        self.raw["scores"][0, ..., 1, 1] = -self.raw["scores"][2, ..., 1, 1]
        self.lock = policy.policy(self.raw["scores"])
        self.raw["pred"] = self.lock["pred"].copy()
        result = self.audit()
        self.assertEqual(result["joulesPerCorrect"][0], -1)
        self.assertFalse(result["directWin"])

    def test_fused_two_changes_allowed_not_three(self):
        for count in range(1, 4):
            self.raw["scores"][5, 0, count, 1, 1] *= -1
            self.lock = policy.policy(self.raw["scores"])
            self.raw["pred"] = self.lock["pred"].copy()
            self.assertEqual(self.audit()["fusedPass"], count <= 2)

    def test_prefix_and_per_request_work_tampering(self):
        for key, arm, j in (
            ("forwards", 2, 1),
            ("cacheBytes", 3, 2),
            ("tokens", 5, 2),
            ("tokens", 2, 0),
            ("sequence", 1, 0),
        ):
            with self.subTest(key=key, arm=arm):
                index = (arm, j) if key == "sequence" else (arm, 1, j)
                self.raw[key][index] += 1
                with self.assertRaises(AssertionError):
                    self.audit()
                self.raw[key][index] -= 1

    def test_raw_verdict_cannot_disagree_with_scores(self):
        self.raw["pred"][5, 3, 2] ^= 1
        with self.assertRaisesRegex(AssertionError, "raw pred"):
            self.audit()
