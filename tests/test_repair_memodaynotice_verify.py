"""Synthetic evidence, paired report predictions and resource accounting."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaynotice_policy as policy
import rtm_repair_memodaynotice_score as score
import rtm_repair_memodaynotice_verify as verify
import rtm_repair_memodaytransfer_service as service

SEED = 871
ROWS = tuple(
    tuple(tuple(f"{k}-{lang}-{j}" for j in range(5)) for lang in range(2))
    for k in range(32)
)


def example():
    obs = service.inputs(SEED, SEED + 1)
    source = service.labels(SEED)["source"]
    chosen = obs["choice"][0].copy()
    probe, calls = obs["probe"][0].copy(), obs["calls"][0]
    bad = np.random.default_rng(SEED + 2).permutation(np.where(calls)[0])[:6]
    probe[bad, 2] = probe[bad, 0] + probe[bad, 1] - probe[bad, 2]
    chosen[bad] ^= 1
    rng = np.random.default_rng(SEED + 3)
    bits, display, reports, questions = [], [], [], []
    for row in ROWS:
        for q, ya, na, yb, nb in row:
            questions.append(q)
            bits.append(rng.permutation([[0, 0], [0, 1], [1, 0], [1, 1]]))
            display.append(rng.permutation([0, 0, 1, 1]))
            reports.append([(ya if a else na, yb if b else nb) for a, b in bits[-1]])
    public = {
        "questions": np.array(questions),
        "reports": np.array(reports),
        "display": np.array(display),
        "calls": calls,
        "probe": probe,
        "histories": obs["histories"],
        "changed": obs["changed"],
    }
    p = np.arange(64)
    truth = {
        "source": source,
        "truth": np.array(bits),
        "target": np.array(bits)[p, :, source],
    }
    rng = np.random.default_rng(SEED + 5)
    ep = {"choice": chosen, "order": np.stack([rng.permutation(6) for _ in range(8)])}
    return public, ep, truth


def measurements(ep, truth):
    p = np.arange(64)
    selected = ep["choice"]
    rng = np.random.default_rng(91)
    scores = np.zeros((64, 7, 4, 2, 2))
    scores[..., 0] = 10  # Equal digit preference on both prompts cancels.
    scores[:, 1:3, :, 1, 1] = truth["truth"].transpose(0, 2, 1) * 2 - 1
    scores[:, 3:5] = rng.normal(size=scores[:, 3:5].shape)
    scores[:, 5] = scores[p, 2 - selected]
    scores[:, 6] = scores[p, 1 + selected]
    direct = np.zeros((64, 2, 4, 2, 2))
    arithmetic = (5 * (p % 8) + p // 8) % 8
    math_scores = np.repeat(np.eye(8)[arithmetic, None], 7, axis=1)
    locked = policy.policy(scores, direct, math_scores)
    chosen = locked["pred"][p, :, selected, 0].T
    timed = np.zeros((6, 64, 2, 2, 2))
    timed[1, :, 0] = scores[:, 0, 0]
    for arm, base in ((2, 1), (3, 3)):
        timed[arm, :, 0] = scores[p, base + selected, 0]
        timed[arm + 2, :, 0] = timed[arm, :, 0]
        timed[arm + 2, :, 1] = scores[p, base + 1 - selected, 0]
    width = np.repeat([[0], [1], [1], [1], [2], [2]], 64, axis=1)
    tokens = 128 * width
    tokens[0] = 64
    durations = np.tile(np.linspace(1, 15, 64), (6, 1))
    raw = {
        "scores": scores,
        "directScores": direct,
        "mathScores": math_scores,
        "arithmetic": arithmetic,
        "order": ep["order"],
        "timedPred": chosen[[0, 1, 2, 3, 6, 7]],
        "timedScores": timed,
        "wallMs": durations,
        "cpuMs": durations / 3,
        "peakExtra": np.maximum(1, width) * 10000,
        "cacheBytes": width * 1024,
        "storageBytes": width * 2048,
        "baseBytes": np.full((6, 64), 1234),
        "forwards": 1 + (width > 0),
        "tokens": tokens,
        "mJ": np.tile([820, 1820], (6, 8, 1)),
    }
    return raw, locked


class NoticeVerifyTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(verify, "SEED", SEED))
        self.enterContext(patch.object(verify, "ROWS", ROWS))
        self.obs, self.ep, self.truth = example()
        self.raw, self.lock = measurements(self.ep, self.truth)

    def audit(self):
        return verify.audit(self.raw, self.ep, self.truth, self.lock)

    def test_full_replay_and_perturbed_interval(self):
        lock = {k: np.stack([x, x]) for k, x in self.lock.items()}
        result = score.summarize([self.raw] * 2, self.ep["choice"], lock, self.truth)
        panels = dict(
            enumerate([self.obs, self.ep, self.raw, self.raw, lock, result], 8853)
        )
        with (
            patch.object(verify.data, "read", side_effect=panels.__getitem__),
            patch.object(verify.data, "PINS", {n: str(n) for n in panels}),
            patch.object(verify.data, "labels", return_value=self.truth),
        ):
            meta, v = verify.report()
            self.assertEqual(meta["run"], 8859)
            for k in ("reproduced", "passed", "costPass"):
                np.testing.assert_array_equal(v[k], True)
            result["ci"][0, 1, 0] += 0.01
            with self.assertRaisesRegex(AssertionError, "ci"):
                verify.report()

    def test_text_assignment_and_probe_order(self):
        self.obs["reports"][0, 0] = self.obs["reports"][0, 1]
        with self.assertRaises(AssertionError):
            verify.evidence(self.obs, self.ep, self.truth)
        obs, ep, truth = example()
        obs["probe"][np.flatnonzero(obs["calls"])[0], 2] ^= 1
        with self.assertRaises(AssertionError):
            verify.evidence(obs, ep, truth)

    def test_ties_and_split_fidelity(self):
        result = self.audit()
        self.assertEqual(result["hits"][0], 128)
        self.assertEqual(result["fidelity"][2], 256)
        self.assertLess(result["hits"][2], 256)
        np.testing.assert_array_equal(result["fidelityByAgreement"][2], 128)
        self.assertEqual(result["joint"][2], 256)
        self.assertEqual(
            result["timedHits"][2],
            (self.truth["target"][:, 0] == self.raw["timedPred"][2]).sum(),
        )

    def test_energy_requires_all_groups(self):
        self.raw["mJ"][0, 4] = [100, 100]
        checked = self.audit()
        self.assertTrue(checked["passed"])
        self.assertFalse(checked["costPass"])
        self.assertEqual(checked["joulesPerCorrect"][0], -1)

    def test_timed_boost_and_cache_mismatch(self):
        self.raw["timedPred"][4, 3] ^= 1
        with self.assertRaisesRegex(AssertionError, "timedPred"):
            self.audit()
        self.raw["timedPred"][4, 3] ^= 1
        self.raw["cacheBytes"][5, 5] -= 1
        with self.assertRaisesRegex(AssertionError, "cacheBytes"):
            self.audit()

    def test_lock_margins_are_verified_before_aggregation(self):
        self.lock["margins"][4, 3, 1, 2] += 0.01
        with self.assertRaisesRegex(AssertionError, "margins"):
            self.audit()

    def test_direct_cannot_depend_on_the_other_report(self):
        self.raw["directScores"][2, 1, 3] += 1
        with self.assertRaisesRegex(AssertionError, "direct duplicate"):
            self.audit()
