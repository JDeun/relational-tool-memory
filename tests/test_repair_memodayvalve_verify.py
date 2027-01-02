"""Synthetic source slots, independently repeated wording and causal routing."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaytransfer_service as service
import rtm_repair_memodayvalve_policy as policy
import rtm_repair_memodayvalve_score as scoring
import rtm_repair_memodayvalve_verify as verify

SEED = 912
ROWS = tuple(
    tuple(tuple(f"{i}-{lang}-{j}" for j in range(9)) for lang in range(2))
    for i in range(32)
)


def example():
    old = service.inputs(SEED, SEED + 1)
    source = service.labels(SEED)["source"]
    probe, calls = old["probe"][0], old["calls"][0]
    bit = old["choice"][0]
    bad = np.random.default_rng(SEED + 2).permutation(np.where(calls)[0])[:6]
    bit[bad] ^= 1
    probe[bad, 2] = probe[bad, 0] + probe[bad, 1] - probe[bad, 2]
    rng = np.random.default_rng(SEED + 3)
    questions, reports, bits, display = [], [], [], []
    for pair in ROWS:
        for row in pair:
            answer = rng.permutation([[0, 0], [0, 1], [1, 0], [1, 1]])
            bits.append(answer)
            display.append(rng.permutation([0, 0, 1, 1]))
            questions.append(row[0])
            variants = np.empty((4, 2), dtype=np.int64)
            for b in range(2):
                for k in range(2):
                    variants[answer[:, b] == k, b] = rng.permutation(2)
            reports.append(np.array(row)[2 + 2 * np.arange(2) - answer + 4 * variants])
    obs = {
        "histories": old["histories"],
        "changed": old["changed"],
        "probe": probe,
        "calls": calls,
        "questions": np.array(questions),
        "reports": np.array(reports),
        "display": np.array(display),
    }
    order = np.random.default_rng(SEED + 5)
    ep = {
        "choice": bit,
        "order": np.stack([order.permutation(5) for _ in range(8)]),
        "median": 2.0 + np.arange(64).reshape(2, 2, 2, 8),
    }
    truth = {
        "source": source,
        "truth": np.array(bits),
        "target": np.array(bits)[np.arange(64), :, source],
    }
    return obs, ep, truth


def capture(ep, truth, model):
    p, bit = np.arange(64), ep["choice"]
    median = ep["median"][model]
    scores = np.zeros((64, 3, 7, 4, 2, 2))
    scores[:, 1, 1:3, :, 0, 0] = median[p // 32, p % 2, 2, None, None] + truth[
        "truth"
    ].transpose(0, 2, 1)
    scores[:, 1, 5] = scores[p, 1, 2 - bit]
    scores[:, 1, 6] = scores[p, 1, 1 + bit]
    direct = np.zeros((64, 2, 4, 2, 2))
    n = 8 * (2 * (p // 16) + p % 2) + (p // 2) % 8
    arithmetic = (5 * (n % 8) + n // 8) % 8
    math = np.repeat(np.eye(8)[arithmetic, None], 7, axis=1)
    slots = np.zeros((64, 7, 3, 4), dtype=np.float32)
    slots[:, :, 0, 0] = 3
    slots[:, :, 1, 1] = 4
    slots[:, 0, 2, 2] = 1
    slots[:, (1, 3), 2, 0] = 2
    slots[:, (2, 4), 2, 1] = 2
    slots[p, 5, 2, 1 - bit] = 1
    slots[p, 6, 2, bit] = 1
    cosine = (slots[:, :, 2, :2] > 0).astype(np.float32)
    lock = policy.policy(scores, direct, math, cosine, median)
    shape = (5, 64, 4)
    timed = np.zeros((*shape, 2, 2))
    timed[2] = scores[p, 1, 1 + bit]
    sim = np.zeros((*shape, 2), dtype=np.float32)
    sim[2] = cosine[p, 1 + bit, None]
    sim[3] = cosine[p, 3 + bit, None]
    forwards = np.ones(shape, dtype=np.int64)
    forwards[1:, :, 0] = 2
    wall = np.full(shape, 9.0)
    wall[2] = 7
    cache = np.full(shape, 1024)
    cache[0] = 0
    return {
        "order": ep["order"],
        "scores": scores,
        "directScores": direct,
        "mathScores": math,
        "arithmetic": arithmetic,
        "layer": np.full(64, 2),
        "slots": slots,
        "cosine": cosine,
        "timedCosine": sim,
        "timedScores": timed,
        "timedPred": lock["pred"][p, :, bit].transpose(1, 0, 2)[[0, 2, 5, 6, 4]],
        "wallMs": wall,
        "cpuMs": wall / 5,
        "forwards": forwards,
        "tokens": forwards * 64,
        "cacheBytes": cache,
        "storageBytes": 2 * cache,
        "baseBytes": np.full(shape, 1024),
        "peakExtra": np.full(shape, 3000),
        "reserved": np.full(shape, 8192),
        "mJ": np.tile([25, 1025], (5, 8, 1)),
    }, lock


class ValveVerifyTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(verify, "SEED", SEED))
        self.enterContext(patch.object(verify, "ROWS", ROWS))
        self.obs, self.ep, self.truth = example()
        self.raw, self.lock = capture(self.ep, self.truth, 0)

    def audit(self):
        return verify.audit(self.raw, self.ep, self.lock, self.truth, 0)

    def test_full_replay_and_distinct_wording(self):
        second, lock = capture(self.ep, self.truth, 1)
        merged = {k: np.stack([v, lock[k]]) for k, v in self.lock.items()}
        score = scoring.summarize(
            [self.raw, second], self.ep["choice"], merged, self.truth
        )
        snapshots = dict(
            enumerate([self.obs, self.ep, self.raw, second, merged, score], 8894)
        )
        snapshots[8870] = {"median": self.ep["median"].copy()}
        with (
            patch.object(verify.data, "read", side_effect=snapshots.__getitem__),
            patch.object(verify.centered, "read", side_effect=snapshots.__getitem__),
            patch.object(verify.data, "PINS", {k: str(k) for k in snapshots}),
            patch.object(verify.data, "labels", return_value=self.truth),
        ):
            meta, result = verify.report()
            self.assertEqual(meta["run"], 8900)
            for key in ("passed", "safety", "unique", "costPass"):
                np.testing.assert_array_equal(result[key], True)
            np.testing.assert_array_equal(result["maxCosError"], 0)
            np.testing.assert_array_equal(result["timedRouteDrift"], 0)
            self.obs["reports"][0, :2, 0] = self.obs["reports"][0, 1::-1, 0].copy()
            with self.assertRaisesRegex(AssertionError, "reports"):
                verify.report()

    def test_gpu_tie_and_near_tie_kept_after_independent_check(self):
        self.raw["cosine"][0, 0, 1] = 1e-6
        self.lock["route"][0, 0] = 1
        row, error, drift = self.audit()
        self.assertAlmostEqual(error, 1e-6)
        np.testing.assert_array_equal(drift, [0, 0, 4])
        np.testing.assert_array_equal(row["routeHits"], [128, 128])
        self.assertEqual(row["conflictJoint"][5], 128)
        self.assertEqual(row["joint"][5], 256)
        self.raw["cosine"][0, 0, 1] = 3e-5
        with self.assertRaisesRegex(AssertionError, "cosine"):
            self.audit()

    def test_invalid_slot_or_layer(self):
        self.raw["layer"][0] = 0
        with self.assertRaisesRegex(ValueError, "layer"):
            self.audit()
        self.raw["layer"][0] = 2
        self.raw["slots"][0, 1, 2] = 0
        with self.assertRaisesRegex(AssertionError, "cosine"):
            self.audit()

    def test_drift_blocks_cost_claim(self):
        self.raw["timedScores"][0, 0, 1, 0, 0] = 100
        self.raw["timedPred"][0, 0, 1] = 1
        row, _, _ = self.audit()
        self.assertFalse(row["costPass"])
        self.assertTrue(row["passed"])
        self.assertEqual(row["drift"][0], 1)

    def test_equal_token_length_and_timed_decisions(self):
        self.raw["tokens"][2, 0, 2] -= 1
        with self.assertRaisesRegex(AssertionError, "tokens"):
            self.audit()
        self.raw["tokens"][2, 0, 2] += 1
        self.raw["timedPred"][2, 0, 2] ^= 1
        with self.assertRaisesRegex(AssertionError, "timedPred"):
            self.audit()

    def test_energy_filter_delta_uses_plain_control(self):
        self.raw["mJ"][1, 3] = [-1, -1]
        row, _, _ = self.audit()
        self.assertEqual(row["filterDelta"][-1], -1)
        self.assertEqual(row["filterDelta"][0], -512)
        self.assertTrue(row["costPass"])
