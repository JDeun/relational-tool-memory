"""Synthetic checks for the shared-coefficient, two-panel comparison."""

import unittest

import numpy as np
from rtm_repair_memodaydory_replicate import compare, resources, totals


def matrices():
    weights, frozen = {}, {}
    for i, path in enumerate(("directX", "directZ", "rtm"), 1):
        for tag in "WV":
            value = np.arange(6, dtype=np.float32).reshape(2, 3) + 10 * i + (tag == "V")
            weights["margin_" + path + tag] = value
            frozen[tag.lower() + str(i)] = value.copy()
    return weights, frozen


def batches():
    batch = np.array([1, 8, 3, 7, 2, 6, 4, 5], np.int64)
    arm = np.arange(1, 5, dtype=np.int64)[:, None]
    ns = (batch * arm + 1) * 100_000_000
    baseline = (32 * arm + 2 * batch) * (1 << 20)
    peak = baseline + (10 - batch) * (1 << 19)
    hits = (arm * batch + 2) % 9
    return ns, peak, baseline, hits


class SharedCoefficients(unittest.TestCase):
    def test_exact_match_required_for_all_six(self):
        weights, frozen = matrices()
        self.assertIs(compare(weights, frozen), True)
        for name, array in frozen.items():
            altered = array.copy()
            altered[0, 1] = np.nextafter(array[0, 1], np.float32(np.inf))
            with (
                self.subTest(name=name),
                self.assertRaises((ValueError, AssertionError)),
            ):
                compare(weights, {**frozen, name: altered})

    def test_shapes_types_and_missing_key(self):
        weights, frozen = matrices()
        for changed in (frozen["v1"].T, frozen["v1"].astype(np.float64)):
            with self.assertRaises((ValueError, AssertionError)):
                compare(weights, {**frozen, "v1": changed})
        del weights["margin_directZW"]
        with self.assertRaises((KeyError, ValueError)):
            compare(weights, frozen)


class ReplicateTotals(unittest.TestCase):
    def setUp(self):
        self.layout = ((13 * np.arange(32) + 7) % 32).reshape(8, 4)
        good = np.empty((4, 8, 4, 2), bool)
        self.context = np.zeros((4, 8), np.int64)
        self.batch = np.zeros_like(self.context)
        for p, b, q, r in np.ndindex(good.shape):
            item = self.layout[b, q]
            hit = (item + 3 * r + 2 * b) % 7 <= p
            good[p, b, q, r] = hit
            self.context[p, item // 4] += int(hit)
            self.batch[p, b] += int(hit)
        self.good = good

    def test_counts_follow_item_and_physical_batch(self):
        context, batch = totals(self.good, self.layout)
        for result, want in ((context, self.context), (batch, self.batch)):
            self.assertIn(result.dtype.kind, "iu")
            np.testing.assert_array_equal(result, want)
        self.assertFalse(np.array_equal(batch, context))
        # Moving whole batches changes the timing groups but not the context sums.
        other, permuted = totals(self.good[:, ::-1], self.layout[::-1])
        np.testing.assert_array_equal(other, context)
        np.testing.assert_array_equal(permuted, batch[:, ::-1])

    def test_invalid_layout_and_correctness(self):
        layout, good = self.layout, self.good
        duplicate = layout.copy()
        duplicate[0, 0] = duplicate[0, 1]
        for g, ids in (
            (good, duplicate),
            (good, layout + 1),
            (good, layout.ravel()),
            (good, layout.astype(float)),
            (good[:3], layout),
            (good.astype(int), layout),
        ):
            with self.assertRaises(ValueError):
                totals(g, ids)


class ReplicateResources(unittest.TestCase):
    def test_peak_p95_and_matched_omissions(self):
        ns, peak, baseline, hits = batches()
        report = resources(ns, peak, baseline, hits)
        np.testing.assert_allclose(report["peakMiB"], peak.max(1) / 2**20)
        np.testing.assert_allclose(report["extraMiB"], (peak - baseline).max(1) / 2**20)
        expected = []
        for row in ns:
            low, high = sorted(row)[-2:]
            expected.append((0.35 * low + 0.65 * high) / 1e9)
        np.testing.assert_allclose(report["p95Seconds"], expected, rtol=1e-12)
        for direct, record in zip((1, 2), report["ratios"], strict=True):
            ratios = []
            for omit in range(-1, 8):
                keep = [b for b in range(8) if b != omit]
                per_hit = [sum(ns[i, keep]) / sum(hits[i, keep]) for i in (3, direct)]
                ratios.append(per_hit[0] / per_hit[1])
            self.assertAlmostEqual(record["full"], ratios[0])
            np.testing.assert_allclose(
                record["range"], [min(ratios[1:]), max(ratios[1:])]
            )

    def test_zero_hits_and_partial_omissions(self):
        ns, peak, baseline, hits = batches()
        hits[1] = 0
        hits[3] = 0
        hits[3, 4] = 2
        x, z = resources(ns, peak, baseline, hits)["ratios"]
        self.assertIsNone(x["full"])
        self.assertIsNone(x["range"])
        self.assertIsNotNone(z["full"])
        valid = []
        for omit in range(8):
            if omit == 4:
                continue
            keep = np.arange(8) != omit
            valid.append(
                ns[3, keep].sum() / 2 * hits[2, keep].sum() / ns[2, keep].sum()
            )
        np.testing.assert_allclose(z["range"], [min(valid), max(valid)])
        hits[3] = 0
        for record in resources(ns, peak, baseline, hits)["ratios"]:
            self.assertIsNone(record["full"])
            self.assertIsNone(record["range"])

    def test_malformed_batches(self):
        ns, peak, baseline, hits = batches()
        for args in (
            (ns[:3], peak, baseline, hits),
            (ns, peak, baseline, hits[:, :7]),
            (ns.astype(float), peak, baseline, hits),
            (ns * 0, peak, baseline, hits),
            (ns, baseline, peak, hits),
            (ns, peak, baseline, -hits),
            (ns, peak, baseline, hits + 9),
        ):
            with self.assertRaises(ValueError):
                resources(*args)
