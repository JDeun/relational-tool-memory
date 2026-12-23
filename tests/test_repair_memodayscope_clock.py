"""Synthetic CPU benchmark and independent latency calculations."""

import unittest

import numpy as np
from rtm_repair_memodayscope_clock import benchmark, design, summarize


def _times():
    raw = {}
    for batch, n in ((1, 128), (8, 32)):
        x = np.empty((n, 4, 4), dtype=np.float64)
        x[..., 0] = [2, 4, 1, 8]
        x[..., 1] = [0, 1, 2, 4]
        x[..., 2] = np.arange(4) * 2**20
        x[..., 3] = x[..., 2] + 10 * 2**20
        raw[f"time{batch}"] = x
    return raw


class TestScopeClock(unittest.TestCase):
    def test_matching_rotation_warmup_and_output(self):
        events = []

        def reader(p, o, arm):
            self.assertEqual(p.dtype, np.int64)
            self.assertEqual(o.dtype, np.int64)
            events.append((tuple(p), tuple(o), arm))
            return (p + o + arm) % 8

        raw = benchmark([lambda p, o, j=j: reader(p, o, j) for j in range(4)], "cpu")
        for name, planned in design().items():
            np.testing.assert_array_equal(raw[name], planned)
        expected = []
        for batch, n in ((1, 128), (8, 32)):
            p, o, plan = [raw[f"{key}{batch}"] for key in ("p", "o", "plan")]
            self.assertEqual(p.shape, (n, batch))
            self.assertEqual(o.shape, (n, batch))
            self.assertEqual(np.unique(p).size, n * batch)
            self.assertTrue(((p >= 0) & (p < 256)).all())
            np.testing.assert_array_equal(
                np.bincount(o.ravel()), np.full(32, n * batch // 32)
            )
            blocks = plan.reshape(-1, 4, 4)
            for axis in (1, 2):
                np.testing.assert_array_equal(
                    np.sort(blocks, axis=axis),
                    np.broadcast_to(
                        np.arange(4).reshape((1, 4, 1) if axis == 1 else (1, 1, 4)),
                        blocks.shape,
                    ),
                )
            for i in [*range(4), *range(n)]:
                expected.extend((tuple(p[i]), tuple(o[i]), arm) for arm in plan[i])
            oracle = ((p + o)[:, None, :] + np.arange(4)[None, :, None]) % 8
            np.testing.assert_array_equal(raw[f"pred{batch}"], oracle, strict=True)
            self.assertEqual(raw[f"time{batch}"].shape, (n, 4, 4))
            np.testing.assert_array_equal(raw[f"time{batch}"][..., 2:], 0)
        self.assertEqual(events, expected)

    def test_resource_units_and_direction(self):
        raw = _times()
        raw["time8"][0, 1, 2] = 7 * 2**20
        raw["time8"][-1, 1, 3] = 16 * 2**20
        stats = summarize(raw)
        wall = np.array([2, 4, 1, 8])
        for i, b in enumerate((1, 8)):
            np.testing.assert_array_equal(stats["p50"][i], wall)
            np.testing.assert_array_equal(stats["p95"][i], wall)
            np.testing.assert_allclose(stats["cpuMs"][i], np.array([0, 1, 2, 4]) / b)
            np.testing.assert_allclose(stats["rps"][i], 1000 * b / wall)
            change = np.array([-50, 100, -75])
            np.testing.assert_array_equal(stats["change"][i], change)
            np.testing.assert_array_equal(
                stats["interval"][i], np.repeat(change[:, None], 2, axis=1)
            )
        np.testing.assert_array_equal(stats["peakMiB"][1], [10, 16, 12, 13])
        np.testing.assert_array_equal(stats["incrementMiB"][1], [0, 7, 2, 3])

    def test_same_draws_for_each_arm_and_ratio_of_totals(self):
        raw = _times()
        expected = []
        rng = np.random.default_rng(856805)
        for x in raw.values():
            n = len(x)
            ascending = np.arange(1, n + 1)
            x[:, 0, 0] = ascending
            x[:, 1, 0] = ascending[::-1]
            x[:, 2, 0] = x[:, 3, 0] = ascending
            total = rng.integers(n, size=(4096, n)).sum(1) + n
            reverse = n * (n + 1) - total
            expected.append(
                np.percentile(100 * (total - reverse) / reverse, [2.5, 97.5])
            )
        stats = summarize(raw)
        np.testing.assert_array_equal(stats["change"], 0)
        np.testing.assert_allclose(
            stats["interval"][:, 0], expected, atol=1e-12, rtol=0
        )
        np.testing.assert_array_equal(stats["interval"][:, 1:], 0)
        self.assertAlmostEqual(stats["p95"][0, 0], 1 + 0.95 * 127)

    def test_invalid_record_or_callback(self):
        with self.assertRaises(ValueError):
            benchmark([lambda p, o: np.array([1, 2])] * 4, "cpu")
        with self.assertRaises(ValueError):
            benchmark([None] * 4, "cpu")
        for col, value in ((0, 0), (0, np.nan), (1, -1), (2, -1), (3, 1)):
            raw = _times()
            raw["time1"][0, 3, col] = value
            with self.subTest(col=col), self.assertRaises(ValueError):
                summarize(raw)
        with self.assertRaises(ValueError):
            summarize({})
