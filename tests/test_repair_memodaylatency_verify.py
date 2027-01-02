"""Audit reader order, frozen decisions, paired timings and SQL scope."""

import unittest

import numpy as np
import rtm_repair_memodaylatency_score as score
from rtm_repair_memodaylatency_verify import verify


def fixture():
    marked = np.arange(256) % 128
    reference = np.arange(4 * 256 * 32).reshape(4, 256, 32) % 7
    raw = {"weightBytes": np.arange(4), "centerBytes": np.array([1, 0, 0, 0])}
    rng = np.random.default_rng(857701)
    for b, n in ((1, 128), (8, 32)):
        p = rng.permutation(n * b).reshape(n, b)
        o = rng.permutation(np.arange(n * b) % 32).reshape(n, b)
        if b == 8:
            p, o = p[::-1], o[::-1]
        raw[f"p{b}"], raw[f"o{b}"] = p, o
        for mode in ("full", "cached"):
            k = mode + str(b)
            raw[k + "Pred"] = reference[:, p, o].transpose(1, 0, 2).copy()
            raw[k + "Calls"] = np.array(8 * (n + 4) * b if mode == "full" else 0)
            raw[k + "CacheBytes"] = np.array(0 if mode == "full" else n * b * 100)
            raw[k] = np.zeros((n, 4, 4))
            raw[k][:, :, 0] = np.array([1, 4, 2, 1]) * np.arange(1, n + 1)[:, None]
    return raw, reference, reference[0], marked


class LatencyAuditTest(unittest.TestCase):
    def test_paired_cost_and_recount(self):
        raw, ref, target, marked = fixture()
        raw["cached1Pred"][0, 2, 0] = 7
        out = verify(raw, ref, target, marked)
        np.testing.assert_array_equal(out["accuracy"], [1, 0, 0, 0])
        np.testing.assert_array_equal(out["change"][0], [300, 100, 0, 100])
        np.testing.assert_array_equal(out["clear"][0], [True, True, False, True])
        np.testing.assert_array_equal(out["eligible"][2], [True, False, True, False])
        self.assertEqual(out["cacheMatches"][0, 2], 127)
        self.assertEqual(out["correctPerSecond"][0, 0], 1000 / 64.5)

    def test_reject_request_drift_and_cache_leak(self):
        for key in ("o8", "cached1Calls", "full1CacheBytes", "full8Calls"):
            with self.subTest(key=key):
                args = fixture()
                item = args[0][key]
                item.flat[0] = (int(item.flat[0]) + 1) % 32
                with self.assertRaises(AssertionError):
                    verify(*args)

    def test_measurements_use_registered_pairs_and_elapsed_seconds(self):
        raw, ref, target, marked = fixture()
        rng = np.random.default_rng(111)
        for key in score.data.SETTINGS:
            t = raw[key]
            t[:, :, 0] *= rng.uniform(0.8, 1.2, t.shape[:2])
            raw[key + "Pred"][1, 0, 0] = 7
        check = verify(raw, ref, target, marked)
        rows = score.stats.summarize(raw, seed=score.SEED)
        for key, v in rows.items():
            np.testing.assert_allclose(check[key], v, rtol=1e-12, atol=1e-10)
        self.assertFalse(
            np.array_equal(rows["interval"], score.stats.summarize(raw)["interval"])
        )
        np.testing.assert_allclose(
            score.correct_rate(raw, target), check["correctPerSecond"]
        )
        self.assertEqual(check["matches"][1, 0], 255)
        self.assertFalse(check["valid"][1, 0])
        self.assertFalse(check["eligible"][1, 0])
