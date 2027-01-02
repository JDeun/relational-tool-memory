"""Synthetic exact-text cache checks across shuffled and revised notices."""

import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    from rtm_repair_memodaycycle_cache import Cache


def encode(texts):
    code = torch.tensor([sum(map(ord, text)) for text in texts], dtype=torch.long)
    return {
        "scalar": code,
        "grid": code.float()[:, None, None] + torch.arange(6).reshape(2, 3),
    }


@unittest.skipIf(torch is None, "Requires PyTorch")
class CycleCacheTest(unittest.TestCase):
    def test_shuffled_revisions(self):
        cache = Cache()
        rng = np.random.default_rng(37)
        calls = []

        def compile_fn(texts):
            calls.append(texts.copy())
            return encode(texts)

        self.assertEqual((cache.misses, cache.payload), (0, 0))
        history = {}
        for revision in (set(), set(), {0, 14, 79, 96, 127}, set()):
            for slots in rng.permutation(128).reshape(-1, 8):
                texts = [f"공지 {i}" + (" " if i in revision else "") for i in slots]
                needed = [
                    t for i, t in zip(slots, texts, strict=True) if history.get(i) != t
                ]
                before = len(calls)
                result = cache.read(slots, texts, compile_fn)
                self.assertEqual(calls[before:], [needed] if needed else [])
                history.update(zip(slots, texts, strict=True))
                for k, expected in encode(texts).items():
                    torch.testing.assert_close(result[k], expected)
                    result[k].zero_()
                self.assertEqual(cache.payload, 128 * (8 + 6 * 4))
        self.assertEqual(cache.misses, 138)

    def test_exception_and_schema_failure_never_publish_keys(self):
        cache = Cache()
        cache.read([3, 7], ["old", "same"], encode)

        def broken(texts):
            self.assertEqual(texts, ["new"])
            raise RuntimeError("synthetic failure")

        with self.assertRaises(RuntimeError):
            cache.read([7, 3], ["same", "new"], broken)
        for mistake in (
            lambda ts: {},
            lambda ts: {"grid": encode(ts)["grid"]},
            lambda ts: encode(ts * 2),
            lambda ts: {**encode(ts), "grid": torch.zeros(1, 2)},
            lambda ts: {**encode(ts), "scalar": torch.ones(1)},
        ):
            with self.assertRaises(ValueError):
                cache.read([3], ["new"], mistake)
        calls = []

        def record(texts):
            calls.append(texts)
            return encode(texts)

        cache.read([7, 3], ["same", "old"], record)
        result = cache.read([3], ["new"], record)
        self.assertEqual(calls, [["old"], ["new"]])
        torch.testing.assert_close(result["scalar"], encode(["new"])["scalar"])

    def test_slot_and_instance_isolation(self):
        cache = Cache()
        for slots in ([-1], [128], [True], [1.0], [[0]], [7, 7]):
            with self.assertRaises(ValueError):
                cache.read(slots, ["a"] * len(slots), encode)
        with self.assertRaises(ValueError):
            cache.read([1], [None], encode)
        with self.assertRaises(ValueError):
            cache.read([1], [], encode)
        cache.read(torch.tensor([0, 1]), ["A", "A"], encode)
        cache.read([1], ["a"], encode)
        self.assertEqual(cache.misses, 3)
        fresh = Cache()
        fresh.read([1], ["a"], encode)
        self.assertEqual(fresh.misses, 1)
        self.assertEqual(cache.read([], [], encode)["grid"].shape, (0, 2, 3))
