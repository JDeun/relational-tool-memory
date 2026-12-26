"""Replay synthetic schedule traces using the live byte-bounded cache."""

import unittest
from collections import Counter
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayorder_check as check
from rtm_repair_memodaybytes_cache import Cache


def schedules():
    rng = np.random.default_rng(873601)
    first = [(p, b) for p in range(4) for b in rng.permutation(32)]
    second = [
        (p, b) for b in np.random.default_rng(873602).permutation(32) for p in range(4)
    ]
    rng = np.random.default_rng(873603)
    groups = np.split(rng.permutation(32), 4)
    third = [
        (p, b) for group in groups for p in range(4) for b in rng.permutation(group)
    ]
    return np.asarray((first, second, third), dtype=np.int64)


def synthetic():
    lengths = np.full((2, 256, 2), 17, dtype=np.int64)
    lengths[1, :, 1] = 22 + np.arange(256) % 3
    public = {
        "visits": schedules(),
        "test": np.array([f"공지 {i}" + "X" * (i % 13) for i in range(256)]),
        "lengths": lengths,
    }
    batches = [
        np.arange(8 * (k % 32), 8 * (k % 32) + (8 if k % 4 else 0)) for k in range(128)
    ]
    counts = {
        "calls": np.full(128, 34),
        "checks": np.full(128, 2),
        "commits": np.repeat([0, 18], 64),
        "active": np.array(list(map(len, batches))),
    }
    return public, batches, counts


def run_cache(public, batches, counts, model):
    raw = {
        k: np.zeros((4, 3, 128), dtype=np.int64)
        for k in (*counts, "hits", "misses", "evictions", "used", "peak")
    }
    work = np.zeros((4, 3, 128, 3), dtype=np.int64)
    texts = public["test"]
    slots = {text: j for j, text in enumerate(texts)}
    widths = ((8204, 1045, 8, 8), (13320, 1684, 8, 8))[model]
    for j, schedule in enumerate(public["visits"]):
        for arm, n in enumerate(widths):
            cache = Cache(262144)
            for t, (phase, block) in enumerate(schedule):
                at = int(phase * 32 + block)
                ix = batches[at]
                missed = []

                def compile_fn(lines, missing=missed, size=n):
                    missing.extend(slots[line] for line in lines)
                    return {"state": np.empty((len(lines), size), dtype=np.uint8)}

                cache.read(ix, texts[ix], compile_fn)
                for k, v in raw.items():
                    v[arm, j, t] = counts[k][at] if k in counts else getattr(cache, k)
                tokens = public["lengths"][model, missed].ravel()
                calls = sum(1 + (v - 1) // 8 for v in Counter(tokens).values())
                work[arm, j, t] = len(missed), tokens.sum(), calls
    return raw, work


class OrderCheckTest(unittest.TestCase):
    def test_synthetic_lru_and_work(self):
        public, batches, counts = synthetic()
        with patch.object(check, "_access", return_value=(batches, counts)):
            for model, name in enumerate(("qwen", "gemma")):
                raw, work = run_cache(public, batches, counts, model)
                actual = check.verify_trace(public, {}, raw, name)
                np.testing.assert_array_equal(actual, work, strict=True)
                self.assertTrue(actual[0, 0, :, 0].sum() > actual[0, 1, :, 0].sum())
                self.assertEqual(int(actual[2, 0, :, 2].max()), 2 if model == 0 else 4)
                raw["commits"][0, 1, 2] += 1
                with self.assertRaises(AssertionError):
                    check.verify_trace(public, {}, raw, name)
                raw["commits"][0, 1, 2] -= 1
                raw["used"][3, 2, 127] += 1
                with self.assertRaises(AssertionError):
                    check.verify_trace(public, {}, raw, name)

    def test_bad_visit_order(self):
        for j in range(3):
            visits = schedules()
            visits[j, [0, 1]] = visits[j, [1, 0]]
            with self.assertRaises(AssertionError):
                check._order(visits)
