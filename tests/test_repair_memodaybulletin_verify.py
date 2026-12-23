"""Synthetic transfer, text memoization and cost controls for R8879."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaybulletin_policy as policy
import rtm_repair_memodaybulletin_score as scoring
import rtm_repair_memodaybulletin_verify as verify
import rtm_repair_memodaytransfer_service as service

SEED = 912
ROWS = tuple(
    tuple(tuple(f"{i}-{lang}-{j}" for j in range(5)) for lang in range(2))
    for i in range(32)
)


def example():
    old = service.inputs(SEED, SEED + 1)
    source = service.labels(SEED)["source"]
    probe, calls = old["probe"][0], old["calls"][0]
    choice = old["choice"][0]
    bad = np.random.default_rng(SEED + 2).permutation(np.where(calls)[0])[:6]
    choice[bad] ^= 1
    probe[bad, 2] = probe[bad, 0] + probe[bad, 1] - probe[bad, 2]
    rng = np.random.default_rng(SEED + 3)
    questions, reports, bits, display = [], [], [], []
    for pair in ROWS:
        for q, ya, na, yb, nb in pair:
            encoded = rng.permutation([[0, 0], [0, 1], [1, 0], [1, 1]])
            bits.append(encoded)
            display.append(rng.permutation([0, 0, 1, 1]))
            questions.append(q)
            reports.append([(ya if a else na, yb if b else nb) for a, b in encoded])
    obs = {
        "histories": old["histories"],
        "changed": old["changed"],
        "probe": probe,
        "calls": calls,
        "questions": np.array(questions),
        "reports": np.array(reports),
        "display": np.array(display),
    }
    ordering = np.random.default_rng(SEED + 5)
    ep = {
        "order": np.stack([ordering.permutation(5) for _ in range(8)]),
        "choice": choice,
        "median": 2.0 + np.arange(64).reshape(2, 2, 2, 8),
    }
    truth = {
        "source": source,
        "truth": np.array(bits),
        "target": np.array(bits)[np.arange(64), :, source],
    }
    return obs, ep, truth


def capture(obs, ep, truth, model):
    p = np.arange(64)
    bit = ep["choice"]
    threshold = ep["median"][model]
    internal = threshold[p // 32, p % 2, 2]
    scores = np.zeros((64, 7, 4, 2, 2))
    scores[:, 1:3, :, 0, 0] = internal[:, None, None] + truth["truth"].transpose(
        0, 2, 1
    )
    scores[:, 5] = scores[p, 2 - bit]
    scores[:, 6] = scores[p, 1 + bit]
    direct = np.zeros((64, 2, 4, 2, 2))
    n = 8 * (2 * (p // 16) + p % 2) + (p // 2) % 8
    labels = (n // 8 + 5 * (n % 8)) % 8
    arithmetic = np.repeat(np.eye(8)[labels, None], 7, axis=1)
    frozen = policy.policy(scores, direct, arithmetic, threshold)
    shape = (5, 64, 4)
    timed = np.zeros((*shape, 2, 2))
    timed[2] = scores[p, 1 + bit]
    forwards = np.ones(shape, dtype=np.int64)
    forwards[2:, :, 0] = 2
    for i, b in enumerate(bit):
        observed = set()
        for j, text in enumerate(obs["reports"][i, :, b]):
            forwards[1, i, j] = int(text not in observed)
            observed.add(text)
    wall = np.full(shape, 4.0)
    wall[0] = 10
    wall[1] = np.where(forwards[1], 10, 3)
    cache = np.full(shape, 2048)
    cache[:2] = 0
    return {
        "order": ep["order"],
        "scores": scores,
        "directScores": direct,
        "mathScores": arithmetic,
        "arithmetic": labels,
        "timedScores": timed,
        "timedPred": frozen["pred"][p, :, bit].transpose(1, 0, 2)[[0, 0, 2, 3, 1]],
        "forwards": forwards,
        "tokens": forwards * 80,
        "cacheBytes": cache,
        "storageBytes": 2 * cache,
        "peakExtra": np.full(shape, 5000),
        "reserved": np.full(shape, 7000),
        "baseBytes": np.full(shape, 1000),
        "wallMs": wall,
        "cpuMs": wall / 5,
        "mJ": np.tile([200, 1200], (5, 8, 1)),
    }, frozen


class BulletinVerifyTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(verify, "SEED", SEED))
        self.enterContext(patch.object(verify, "ROWS", ROWS))
        self.obs, self.ep, self.truth = example()
        self.raw, self.lock = capture(self.obs, self.ep, self.truth, 0)

    def audit(self):
        return verify.audit(self.obs, self.ep, self.raw, self.lock, self.truth, 0)

    def test_frozen_replay_and_perturbed_threshold(self):
        second, lock = capture(self.obs, self.ep, self.truth, 1)
        merged = {k: np.stack([v, lock[k]]) for k, v in self.lock.items()}
        score = scoring.summarize(
            [self.raw, second], self.ep["choice"], merged, self.truth
        )
        snapshots = dict(
            enumerate([self.obs, self.ep, self.raw, second, merged, score], 8873)
        )
        snapshots[8870] = {"median": self.ep["median"].copy()}
        with (
            patch.object(verify.data, "read", side_effect=snapshots.__getitem__),
            patch.object(verify.centered, "read", side_effect=snapshots.__getitem__),
            patch.object(verify.data, "PINS", {k: str(k) for k in snapshots}),
            patch.object(verify.data, "labels", return_value=self.truth),
        ):
            meta, result = verify.report()
            self.assertEqual(meta["run"], 8879)
            for key in result:
                np.testing.assert_array_equal(result[key], True, err_msg=key)
            self.ep["median"][0, 1, 1, 2] -= 1
            with self.assertRaisesRegex(AssertionError, "frozen threshold"):
                verify.report()

    def test_strict_threshold_for_restoration_and_timed_requests(self):
        row = self.audit()
        np.testing.assert_array_equal(row["yes"][:, 2], [256, 128])
        np.testing.assert_array_equal(row["joint"][:, 2], [64, 256])
        self.assertEqual(row["restoredMatch"], 256)
        self.assertEqual(row["forwards"][1], 128)
        self.raw["timedPred"][2, 7, 1] ^= 1
        with self.assertRaisesRegex(AssertionError, "timedPred"):
            self.audit()

    def test_memo_first_use_and_repeated_scores(self):
        i, j = np.argwhere(self.raw["forwards"][1] == 0)[0]
        self.raw["timedScores"][1, i, j] += 1
        with self.assertRaisesRegex(AssertionError, "memo logits"):
            self.audit()
        self.raw["timedScores"][1, i, j] -= 1
        self.raw["tokens"][1, i, j] = 1
        with self.assertRaisesRegex(AssertionError, "memo tokens"):
            self.audit()

    def test_cost_uses_both_direct_paths_and_exact_memo_cutoff(self):
        self.raw["mJ"][1, 1] = [-1, -1]
        check = self.audit()
        self.assertTrue(check["memoPass"])
        self.assertFalse(check["costPass"])
        self.raw["wallMs"][1, 0, 1] += 0.01
        self.assertFalse(self.audit()["memoPass"])

    def test_arithmetic_requires_language_alignment(self):
        self.raw["arithmetic"] = (5 * (np.arange(64) % 8) + np.arange(64) // 8) % 8
        with self.assertRaises(AssertionError):
            self.audit()

    def test_memo_answer_drift_is_counted(self):
        self.raw["timedScores"][0, 0, 0, 0, 0] = 100
        self.raw["timedPred"][0, 0, 0] = 1
        row = self.audit()
        self.assertEqual(row["memoDrift"], 1)
        self.assertFalse(row["memoPass"])
        self.assertFalse(row["costPass"])
