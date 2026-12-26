"""Toy exhaustive assignments and synthetic source-trust replay."""

import unittest
from itertools import combinations
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayvalvebound_policy as policy
import rtm_repair_memodayvalvebound_score as scoring
import rtm_repair_memodayvalvebound_verify as verify


def example():
    rng = np.random.default_rng(81)
    p = np.arange(64)
    source = p % 2
    choice = source ^ (p % 4 == 3)
    history = np.tile([[1, 5, 1], [4, 6, 4]], (64, 1, 1))
    history[::5, 0, 2] = 5
    obs = {
        "calls": (p % 8 < 3).astype(np.int64),
        "histories": history,
        "changed": p % 2,
    }
    weight = np.array([2 / 3, 0.5, 0.9])
    lock = policy.choose(obs, weight)
    reports = np.stack([rng.permutation([[0, 0], [0, 1], [1, 0], [1, 1]]) for _ in p])
    target = reports[p, :, source]
    truth = {"source": source, "truth": reports, "target": target}
    pred = rng.integers(2, size=(64, 10, 2, 4))
    pred[p, 5, choice] = target ^ (1 - lock["apply"][:, None])
    pred[p, 2, choice] = target ^ lock["apply"][:, None]
    raw = {
        "wallMs": rng.uniform(1, 4, (5, 64, 4)),
        "timedPred": pred[p, :, choice].transpose(1, 0, 2)[[0, 2, 5, 6, 4]],
    }
    return obs, weight, lock, choice, truth, pred, raw


class BoundVerifyTest(unittest.TestCase):
    def test_tiny_panel_matches_exhaustive_search(self):
        yes = np.array([2, 3, -3, 1, 2, 0, -4])
        wrong = np.array([-4, 0, 1, 2, 2, -1, 2])
        minimum, maximum, expected = verify.bounds(yes, wrong)
        for k in range(len(yes) + 1):
            totals = [
                sum(yes[i] if i in chosen else wrong[i] for i in range(len(yes)))
                for chosen in combinations(range(len(yes)), k)
            ]
            self.assertEqual(minimum[k], min(totals))
            self.assertEqual(maximum[k], max(totals))
            self.assertEqual(expected[k], sum(totals) / len(totals))

    def test_integer_sums_beyond_machine_word(self):
        minimum, maximum, expected = verify.bounds(np.full(64, 4), np.full(64, 3))
        for result in (minimum, maximum, expected):
            np.testing.assert_array_equal(result, 192 + np.arange(65))

    def test_sustained_at_least_one_hit(self):
        rows = [[0.5, 1, 2], [1, 0.9, 2], [2, 1, 0.2], [1, 1, 1]]
        np.testing.assert_array_equal(verify.onset(rows), [1, 2, 3, 0])

    def test_full_replay_and_altered_bound(self):
        obs, weight, lock, choice, truth, pred, raw = example()
        both = np.stack([pred, pred])
        score = scoring.summarize(lock, both, choice, truth, [raw, raw])
        snapshots = {
            8880: {"weight": weight},
            8894: obs,
            8895: {"choice": choice},
            8896: raw,
            8897: raw,
            8898: {"pred": both},
            8901: lock,
            8902: score,
        }
        with (
            patch.object(verify.data, "PINS", {k: str(k) for k in snapshots}),
            patch.object(verify.data, "read", side_effect=snapshots.__getitem__),
            patch.object(verify.ridge, "read", side_effect=snapshots.__getitem__),
            patch.object(verify.valve, "read", side_effect=snapshots.__getitem__),
            patch.object(verify.valve, "labels", return_value=truth),
        ):
            meta, flags = verify.report()
            self.assertEqual(meta["run"], 8903)
            np.testing.assert_array_equal(flags["adaptivePass"], True)
            score["minimum"][0, 2, 47] += 1
            with self.assertRaisesRegex(AssertionError, "minimum"):
                verify.report()

    def test_measured_vs_diagnostic_and_equal_quota(self):
        obs, weight, lock, choice, truth, pred, raw = example()
        mask = verify.allocation(obs, weight, lock)
        np.testing.assert_array_equal(mask[obs["calls"] == 1], True)
        raw["timedPred"][2, 0, 0] ^= 1
        result = verify.audit(mask, pred, choice, truth, raw)
        self.assertEqual(result["hits"][0], 256)
        self.assertEqual(result["timedHits"][0], 255)
        np.testing.assert_array_equal(result["drift"], [1, 0])
        self.assertAlmostEqual(result["goodput"][0], 255000 / result["wallMs"][0])
        lock["uniform"] += 0.01
        with self.assertRaisesRegex(AssertionError, "uniform"):
            verify.allocation(obs, weight, lock)
