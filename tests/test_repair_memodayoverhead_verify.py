"""Synthetic paired-template traces with short CPU timings and exact roots."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayoverhead_policy as policy
import rtm_repair_memodayoverhead_score as score
import rtm_repair_memodayoverhead_verify as verify


def _trace(locker, seed):
    rng = np.random.default_rng(seed)
    n = 6 if locker else 4
    pair = 4 if locker else 3
    pred = (rng.random((n, 64, 4)) < 0.35).astype(np.int64)
    pred[0] = 0
    pred[pair] = 0
    pred[pair, 0, 0] = 1
    ms = rng.uniform(10, 20, (n, 64))
    ms[0] *= 1e-12
    ms[pair] *= 1.7
    before = rng.integers(1000, 100000, (n, 8))
    mj = np.stack((before, before + rng.integers(1, 3000, (n, 8))), axis=-1)
    mj[0] = -1
    if locker:
        return {
            "pred": np.stack((1 - pred, pred)),
            "wallMs": np.stack((ms * 2, ms)),
            "mJ": np.stack((mj, mj)),
        }
    return {"timedPred": pred, "wallMs": ms, "mJ": mj}


class OverheadVerifyTest(unittest.TestCase):
    def setUp(self):
        target = {"target": np.zeros((64, 4), dtype=np.int64)}
        old = {8765: _trace(True, 5), 8766: _trace(True, 6), 8768: target}
        new = {8815: _trace(False, 15), 8816: _trace(False, 16), 8818: target}
        pins = {k: str(k) for k in (*old, *new, 8820, 8821)}
        for obj, name, opts in (
            (verify.locker, "read", {"side_effect": old.__getitem__}),
            (verify.room, "read", {"side_effect": new.__getitem__}),
            (verify.data, "PINS", {"new": pins}),
        ):
            mock = patch.object(obj, name, **opts)
            mock.start()
            self.addCleanup(mock.stop)
        self.new = new
        self.panel = policy.report()[1]
        self.score = score.summarize(**self.panel)

    def test_crossover_and_parallel_or_reversed_lines(self):
        counts = np.array([[8], [4]])
        wall = np.array([[256.0], [64.0]])
        for h, t, root, never in (
            (counts, wall, 2.0, False),
            (counts[::-1], wall[::-1], 2.0, False),
            (counts, wall / 2**40, 2.0 / 2**40, False),
            (counts, counts.astype(float), -1.0, False),
            (counts[::-1], wall, -1.0, True),
            (np.ones_like(counts), wall, -1.0, True),
        ):
            result = verify.crossing(h, t)
            self.assertEqual(result["crossing"], root)
            self.assertEqual(result["neverWins"], never)

    def test_percentiles_interpolate_between_order_statistics(self):
        samples = np.arange(4096, dtype=float)[:, None]
        result = verify._linear_interval(samples[::-1])
        np.testing.assert_array_equal(result, [[102.375, 3992.625]])

    def test_replays_all_metrics_for_microsecond_or_faster_direct(self):
        records = {8820: self.panel, 8821: self.score}
        with patch.object(verify.data, "read", side_effect=records.__getitem__):
            meta, result = verify.report()
        self.assertEqual(meta["run"], 8822)
        np.testing.assert_array_equal(result["reproduced"], True)
        np.testing.assert_array_equal(result["expected"], self.score["expected"])
        self.assertGreater(self.score["estimate"][2, 1, 0], 1e11)
        self.panel["wall"][2, 1, 1, 0] *= 1.01
        with self.assertRaisesRegex(AssertionError, "wall"):
            verify.check(self.panel, self.score)

    def test_tampering_with_threshold_or_interval_is_detected(self):
        for key, index in (
            ("crossing", (1, 0)),
            ("neverWins", (0, 0)),
            ("ci", (2, 1, 5, 0)),
            ("expected", (3, 1)),
        ):
            with self.subTest(key=key):
                modified = self.score[key].copy()
                modified[index] = 1 - modified[index]
                with self.assertRaises(AssertionError):
                    verify.check(self.panel, {**self.score, key: modified})

    def test_invalid_energy_and_zero_hit_sample_rejected(self):
        self.new[8816]["mJ"][3, 0] = [1, 1]
        with self.assertRaisesRegex(ValueError, "energy"):
            verify.check(self.panel, self.score)
        hits = self.panel["hits"][0, 0].copy()
        hits[1, 2] = 0
        with self.assertRaisesRegex(ValueError, "no correct"):
            verify.estimates(
                hits,
                self.panel["wall"][0, 0],
                self.panel["energy"][0, 0],
                True,
                np.eye(8, dtype=int),
            )
