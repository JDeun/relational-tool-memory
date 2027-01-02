"""Synthetic CPU tests for bounded per-notice inference storage."""

import unittest

import numpy as np
from rtm_repair_memodaybytes_cache import Cache

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


def encode(texts):
    return {"id": torch.tensor([ord(t[0]) for t in texts], dtype=torch.int64)}


@unittest.skipIf(torch is None, "Requires PyTorch")
class BytesCacheTest(unittest.TestCase):
    def test_hits_before_misses_and_batch_larger_than_cache(self):
        cache = Cache(34)  # Two single-byte notices, each with one int64.
        batches = []

        def build(texts):
            batches.append(texts)
            return encode(texts)

        def read(notices):
            texts = list(notices)
            slots = np.array([ord(t) for t in texts])
            result = cache.read(slots, texts, build)
            torch.testing.assert_close(result["id"], encode(texts)["id"])
            self.assertLessEqual(cache.used, cache.limit)
            result["id"].zero_()

        read("ab")
        read("ca")  # Hit a before c, evicting b.
        read("ca")
        read("dce")  # Hit c first, then evict a and c. Return c anyway.
        read("ed")
        self.assertEqual(batches, [["a", "b"], ["c"], ["d", "e"]])
        self.assertEqual((cache.misses, cache.hits, cache.evictions), (5, 6, 3))
        self.assertEqual((cache.used, cache.peak), (34, 34))

    def test_utf8_revisions_and_failed_compilation(self):
        cache = Cache(19)
        cache.read([255], ["가"], encode)
        self.assertEqual(cache.used, 19)
        cache.read([255], ["a"], encode)
        self.assertEqual((cache.used, cache.peak, cache.evictions), (17, 19, 0))
        with self.assertRaisesRegex(ValueError, "exceeds"):
            cache.read([255], ["가나"], encode)
        self.assertEqual(cache.used, 0)
        with self.assertRaises(RuntimeError):
            cache.read([255], ["new"], lambda _: (_ for _ in ()).throw(RuntimeError()))
        with self.assertRaisesRegex(ValueError, "schema"):
            cache.read([255], ["a"], lambda _: {"id": torch.ones(1)})
        self.assertEqual(cache.used, 0)
        cache.read([255], ["a"], encode)
        self.assertEqual(cache.hits, 0)
        self.assertEqual(cache.misses, 6)

    def test_contiguous_own_storage_for_views_and_scalars(self):
        cache = Cache(2 * (8 + 1 + 8 + 6 * 4))
        table = torch.arange(18, dtype=torch.float32).reshape(3, 2, 3).transpose(1, 2)
        scalars = torch.arange(3, dtype=torch.int64)
        compiled = {"matrix": table, "id": scalars}
        result = cache.read(torch.arange(3), list("abc"), lambda _: compiled)
        self.assertEqual((cache.used, cache.evictions), (82, 1))
        for key, value in compiled.items():
            torch.testing.assert_close(result[key], value)
            pointers = {value.untyped_storage().data_ptr()}
            for _, row, _ in cache._entries.values():
                t = row[key]
                self.assertTrue(t.is_contiguous())
                self.assertEqual(
                    t.untyped_storage().nbytes(), t.numel() * t.element_size()
                )
                pointers.add(t.untyped_storage().data_ptr())
            self.assertEqual(len(pointers), 3)
            value.zero_()
        again = cache.read([2, 1], ["c", "b"], None)
        for key in compiled:
            torch.testing.assert_close(again[key], result[key][[2, 1]])

    def test_study_limits_and_slot_validation(self):
        def wide(texts):
            return {"row": torch.zeros(1, 2048).expand(len(texts), -1)}

        for limit in (256 * 1024, 4 * 1024**2):
            cache = Cache(limit)
            for start in range(0, 256, 8):
                cache.read(range(start, start + 8), ["물"] * 8, wide)
            capacity = min(256, limit // (8 + 3 + 2048 * 4))
            self.assertEqual(cache.used, capacity * (8 + 3 + 2048 * 4))
            self.assertEqual(cache.peak, cache.used)
            self.assertEqual(cache.evictions, 256 - capacity)
            self.assertEqual(cache.read([], [], None)["row"].shape, (0, 2048))
        for limit in (False, 0, -1, 3.5):
            with self.assertRaises(ValueError):
                Cache(limit)
        for ids in ([1, 1], [-1], [256], [True], [2.5], [[1]]):
            with self.assertRaises(ValueError):
                cache.read(ids, ["a"] * len(ids), wide)


class NumpyCacheTest(unittest.TestCase):
    def test_numpy_row_ownership_and_counts(self):
        matrix = np.arange(12, dtype=np.int16).reshape(2, 2, 3).swapaxes(1, 2)
        ids = np.array([11.0, 12.0], dtype=np.float64)
        cache = Cache(2 * (8 + 1 + 12 + 8))
        first = cache.read(
            np.arange(2), ["x", "y"], lambda _: {"m": matrix, "ids": ids}
        )
        matrix.fill(0)
        ids.fill(0)
        again = cache.read([1, 0], ["y", "x"], None)
        for key, value in again.items():
            np.testing.assert_array_equal(value, first[key][::-1], strict=True)
            for _, row, _ in cache._entries.values():
                self.assertTrue(row[key].flags.owndata and row[key].flags.c_contiguous)
        self.assertEqual(cache.read([], [], None)["ids"].shape, (0,))
        self.assertEqual(
            (cache.hits, cache.misses, cache.used, cache.peak), (2, 2, 58, 58)
        )
        self.assertTrue(
            all(
                type(x) is int
                for x in (
                    cache.hits,
                    cache.misses,
                    cache.used,
                    cache.peak,
                    cache.evictions,
                )
            )
        )

    def test_reject_nonnumeric_and_oversize_before_install(self):
        cache = Cache(16)
        for bad in (np.array(["a"]), np.array([None]), np.array([True]), np.array(0.0)):
            with self.assertRaises(ValueError):
                cache.read([0], ["x"], lambda _, bad=bad: {"a": bad})
        with self.assertRaises(ValueError):
            cache.read(
                [0, 1], ["a", "한글글"], lambda _: {"a": np.zeros(2, dtype=np.float32)}
            )
        self.assertEqual((cache.used, cache.peak), (0, 0))
