"""Production source tracking against short synthetic delivery histories."""

import unittest

import numpy as np
from rtm_repair_memodaymix_extra import replay
from rtm_repair_memodaymix_filter import HELD, TRAIN, forecast, track
from rtm_repair_memodaymix_post import _source
from test_repair_memodaymix_post import _reference, _trial


def _panel():
    # Cross the four streams out of storage order. The two tool processes are
    # independent and each sees exactly one observation per time.
    length = 5
    offset = np.array([[3, 1, 0, 3, 2], [1, 0, 2, 3, 0]])
    active = (4 * np.arange(2)[:, None] + offset) * length + np.arange(length)
    mask = np.zeros(8 * length, dtype=bool)
    mask[active] = True
    m = np.zeros(len(mask))
    m[active] = [[0, 0.25, 1, 0.9, 0.75], [0, 1, 0.125, 0.5, 0.7]]
    match = np.zeros_like(mask)
    match[active] = [[True, False, True, False, True], [False, True, True, True, False]]
    return m, match, mask, length, active


class MixFilterTest(unittest.TestCase):
    def test_selected_evidence_and_probabilities(self):
        m, match, mask, length, active = _panel()
        for source in (TRAIN, HELD, (0.13, 0.25, 0.8)):
            risk, weight, fixed = track(m, match, mask, length, source)
            expected = _source(m[active], match[active], source[0], source[1:])
            np.testing.assert_allclose(risk[active], expected, atol=1e-14, rtol=0)
            for got in (risk, weight, fixed):
                np.testing.assert_array_equal(got[~mask], 0)
            for q, got in ((expected, weight), (0.5, fixed)):
                fresh = (1 - q) * m[active]
                posterior = np.where(match[active], fresh / (fresh + q), 1)
                np.testing.assert_allclose(got[active], posterior, atol=1e-14, rtol=0)
            # An impossible fresh match is a certain echo. A mismatch cannot
            # be an echo. A certain match reveals nothing about the source.
            self.assertEqual(weight[active[0, 0]], 0)
            self.assertEqual(weight[active[1, 0]], 1)
            self.assertAlmostEqual(weight[active[0, 2]], 1 - risk[active[0, 2]])

    def test_no_unallocated_current_or_future_evidence(self):
        m, match, mask, length, active = _panel()
        before = track(m, match, mask, length, TRAIN)
        m[~mask] = 1
        match[~mask] = True
        np.testing.assert_array_equal(track(m, match, mask, length, TRAIN), before)
        match[active[0, 1]] = True
        after = track(m, match, mask, length, TRAIN)
        for a, b in zip(before, after, strict=True):
            np.testing.assert_array_equal(a[active[1]], b[active[1]])
            self.assertEqual(a[active[0, 0]], b[active[0, 0]])
        self.assertEqual(before[0][active[0, 1]], after[0][active[0, 1]])
        self.assertNotEqual(before[1][active[0, 1]], after[1][active[0, 1]])
        self.assertNotEqual(before[0][active[0, 2]], after[0][active[0, 2]])

    def test_invalid_masks_dynamics_and_impossible_events(self):
        m, match, mask, length, active = _panel()
        for row in (active[0, 0], 0):
            changed = mask.copy()
            changed[row] ^= True
            with self.assertRaises(ValueError):
                track(m, match, changed, length, TRAIN)
        for source in ((-0.1, 0.1, 0.9), (0.5, 0.8, 0.8), (0.5, 0, 1)):
            with self.assertRaises(ValueError):
                track(m, match, mask, length, source)
        for bad in (-0.2, 1.2, np.nan, 1):
            changed = m.copy()
            changed[active[1, 0]] = bad
            with self.assertRaises(ValueError):
                track(changed, match, mask, length, TRAIN)
        with self.assertRaises(ValueError):
            track(m[:-1], match[:-1], mask[:-1], length, TRAIN)
        with self.assertRaises(ValueError):
            track(m, match, mask.astype(int), length, TRAIN)

    def test_reject_invalid_third_diagnostics(self):
        (panel, x, _, _, spec), _, _ = _trial()
        sku, extra, length = panel["sku"], x["extra"], spec[2]
        row = np.flatnonzero(extra[0] >= 0)[0]
        for value in (-1, 4, *panel["probes"][row]):
            bad = sku.copy()
            bad[row] = value
            with self.subTest(sku=value), self.assertRaises(ValueError):
                forecast(panel, bad, extra, length)
        for bad in (sku[None], sku[:-1], sku.astype(float)):
            with self.assertRaises(ValueError):
                forecast(panel, bad, extra, length)
        for bad in (
            extra[0],
            extra[:, :-1],
            extra.repeat(2, axis=0),
            extra.astype(float),
            np.where(extra < 0, -2, extra),
            np.where(extra >= 0, 4, extra),
            np.full_like(extra, -1),
            np.zeros_like(extra),
        ):
            with self.assertRaises(ValueError):
                forecast(panel, sku, bad, length)

    def test_current_order_and_wrong_feedback_against_enumeration(self):
        (p, x, policy, _, spec), _, _ = _trial()
        _, streams, length, *test_law = spec
        mask = p["selected"][0]
        old = p["h"][np.arange(len(mask)), p["sku"]]
        mismatch = mask & (old != x["extra"][0])
        self.assertTrue(mismatch.any())
        wrong = {**p, "previous": p["wrongPrevious"]}
        wrong_expected, _ = _reference(
            wrong, x["extra"][0], streams, length, TRAIN, TRAIN[1:], TRAIN[0]
        )
        for panel, order, source, ref, keys in (
            (p, TRAIN, TRAIN, policy["trainExtra"], ("trust", "fixed")),
            (wrong, TRAIN, TRAIN, wrong_expected, ("wrongTrust", "wrongFixed")),
            (p, test_law, HELD, policy["testExtra"], None),
        ):
            base, actual, w, fixed = forecast(
                panel, p["sku"], x["extra"], length, order, source
            )
            np.testing.assert_allclose(actual, ref, rtol=0, atol=1e-12)
            np.testing.assert_array_equal(actual[0], base["filter"])
            np.testing.assert_array_equal(actual[1, ~mask], actual[0, ~mask])
            np.testing.assert_array_equal(actual[2, ~mask], actual[0, ~mask])
            np.testing.assert_allclose(
                actual[1, mismatch], actual[2, mismatch], atol=1e-12, rtol=0
            )
            if keys:
                np.testing.assert_allclose(w, x[keys[0]], rtol=0, atol=1e-12)
                np.testing.assert_allclose(fixed, x[keys[1]], rtol=0, atol=1e-12)
            short = length // 2
            prefix = (np.arange(len(mask)) % length) < short
            inputs = {
                k: panel[k][prefix]
                for k in ("a", "h", "probes", "receipts", "item", "previous")
            }
            _, partial, wp, fp = forecast(
                inputs, p["sku"][prefix], x["extra"][:, prefix], short, order, source
            )
            np.testing.assert_allclose(partial, actual[:, prefix], atol=1e-12, rtol=0)
            np.testing.assert_allclose(wp, w[prefix], atol=1e-12, rtol=0)
            np.testing.assert_allclose(fp, fixed[prefix], atol=1e-12, rtol=0)

    def test_source_rolls_before_allocation(self):
        (p, _, _, _, spec), stale, _ = _trial()
        seed, streams, length = spec[:3]
        actual = replay(seed, streams, length)
        rng = np.random.default_rng(seed + 2)
        current = rng.integers(2, size=streams // 4)
        switches = rng.random((streams // 4, length - 1))
        u = rng.random((streams, length))
        expected = np.empty_like(u, dtype=bool)
        for t in range(length):
            if t:
                current ^= switches[:, t - 1] < 0.04
            for j in range(streams):
                expected[j, t] = u[j, t] < (0.98 if current[j // 4] else 0.02)
        self.assertEqual(actual.dtype, np.bool_)
        np.testing.assert_array_equal(actual, expected.ravel())
        np.testing.assert_array_equal(actual & p["selected"][0], stale)
        self.assertTrue((actual & ~p["selected"][0]).any())
