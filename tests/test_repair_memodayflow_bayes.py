"""Synthetic exhaustive state-path and causal checks for the delivery filters."""

import unittest
from itertools import product

import numpy as np
from rtm_repair_memodayflow_bayes import estimate
from rtm_repair_memodaypair_plan import plan


def _simple(n, length):
    h = np.zeros((n, 8), dtype=np.int64)
    h[:, 4] = 1
    return {
        "a": np.zeros((n, 4, 8), dtype=np.int64),
        "h": h,
        "item": np.full(n, 4),
        "probes": np.tile([0, 1], (n, 1)),
        "receipts": np.zeros((n, 2), dtype=np.int64),
        "previous": np.where(np.arange(n) % length, 1, -1),
        "korean": np.arange(n) % 2 == 0,
    }


def _random(n):
    rng = np.random.default_rng(5813)
    a = rng.integers(4, size=(n, 4, 8))
    h = rng.integers(4, size=(n, 8))
    item = rng.integers(4, 8, size=n)
    row = np.arange(n)
    days = np.where((a[:, 1] != h) & (row[:, None] % 2 == 0), h, a[:, 3])
    policy = plan(a, h)
    first = policy["first"]
    r = days[row, first]
    second = policy["second"][row, r]
    s = days[row, second]
    return {
        "a": a,
        "h": h,
        "item": item,
        "probes": np.column_stack((first, second)),
        "receipts": np.column_stack((r, s)),
        "previous": np.r_[-1, days[row, item][:-1]],
        "korean": row % 2,
    }


def _enumerate(panel, t, switch, rates, feedback):
    # Sum complete paths from the beginning for each requested prefix.
    evidence = np.zeros((t + 1, 2, 4))
    for i in range(t + 1):
        a, h = panel["a"][i], panel["h"][i]
        for old, now, keep in product(range(4), range(4), (False, True)):
            days = a[now].copy()
            p = (0.5 if old == now else 1 / 6) / 4
            for sku in range(8):
                if a[old, sku] == h[sku]:
                    p *= 0.75
                else:
                    p /= 12
                    if keep:
                        days[sku] = h[sku]
            if np.array_equal(days[panel["probes"][i]], panel["receipts"][i]):
                for state, rate in enumerate(rates):
                    evidence[i, state, days[panel["item"][i]]] += p * (
                        rate if keep else 1 - rate
                    )
    prob = np.zeros(4)
    prior = np.zeros(2)
    for path in product(range(2), repeat=t + 1):
        p = 0.5
        for i in range(t):
            signal = evidence[i, path[i]]
            p *= signal[panel["previous"][i + 1]] if feedback else signal.sum()
            p *= switch if path[i] != path[i + 1] else 1 - switch
        prior[path[-1]] += p
        prob += p * evidence[t, path[-1]]
    return prior[1] / prior.sum(), prob / prob.sum()


class DayFlowBayes(unittest.TestCase):
    def test_exact_paths_with_conditional_second_probe(self):
        p = _random(5)
        z = estimate(p, 5, 0.13, 0.07, 0.83)
        for key in ("static", "filter", "noFeedback"):
            np.testing.assert_allclose(z[key].sum(axis=-1), 1, atol=1e-14)
            self.assertEqual(z[key].dtype, np.float64)
        for t in range(5):
            prior, full = _enumerate(p, t, 0.13, (0.07, 0.83), True)
            _, blind = _enumerate(p, t, 0.13, (0.07, 0.83), False)
            np.testing.assert_allclose(z["prior"][t], prior, atol=1e-13, rtol=0)
            np.testing.assert_allclose(z["filter"][t], full, atol=1e-13, rtol=0)
            np.testing.assert_allclose(z["noFeedback"][t], blind, atol=1e-13, rtol=0)
        independent = estimate(p, 5, 0.5, 0.07, 0.83)
        np.testing.assert_allclose(independent["filter"], z["static"], atol=1e-14)

    def test_previous_target_changes_only_the_forward_prefix(self):
        p = _simple(9, 4)
        before = estimate(p, 4, 0.2, 0.1, 0.9)
        np.testing.assert_allclose(before["prior"][::4], 0.5)
        self.assertAlmostEqual(before["prior"][1], 0.74)
        self.assertAlmostEqual(before["filter"][1, 1], 0.692)
        np.testing.assert_allclose(before["noFeedback"][:, 1], 0.5)
        p["previous"][2] = 0
        after = estimate(p, 4, 0.2, 0.1, 0.9)
        for key in before:
            np.testing.assert_array_equal(before[key][:2], after[key][:2])
            np.testing.assert_array_equal(before[key][4:], after[key][4:])
        for key in ("static", "noFeedback"):
            np.testing.assert_array_equal(before[key], after[key])
        self.assertLess(after["prior"][2], before["prior"][2])

    def test_receipts_update_even_without_feedback_and_not_twice(self):
        p = _simple(3, 3)
        p["h"][0, 0] = 1
        p["receipts"][0, 0] = 1
        z = estimate(p, 3, 0.2, 0.1, 0.9)
        self.assertEqual(z["prior"][0], 0.5)
        self.assertEqual(z["filter"][0, 1], 1.0)
        self.assertAlmostEqual(z["prior"][1], 0.74)
        self.assertAlmostEqual(z["noFeedback"][1, 1], 0.692)
        np.testing.assert_allclose(z["filter"][1], z["noFeedback"][1])
        p["previous"][1] = 0
        with self.assertRaisesRegex(ValueError, "delayed"):
            estimate(p, 3, 0.2, 0.1, 0.9)

    def test_future_evidence_and_unused_targets_cannot_change_predictions(self):
        p = _simple(7, 7)
        p["h"][5, 0] = 1
        p["previous"][6] = 0
        before = estimate(p, 7, 0.1, 0.1, 0.9)
        p["receipts"][5, 0] = 1
        p["previous"][6] = 1
        p["target"] = np.arange(7)
        after = estimate(p, 7, 0.1, 0.1, 0.9)
        for key in before:
            np.testing.assert_array_equal(before[key][:5], after[key][:5])
        self.assertEqual(before["prior"][5], after["prior"][5])
        self.assertNotEqual(before["filter"][5, 1], after["filter"][5, 1])
        p["target"] = object()
        again = estimate(p, 7, 0.1, 0.1, 0.9)
        for key in after:
            np.testing.assert_array_equal(again[key], after[key])

    def test_invalid_delays_and_impossible_observations(self):
        for row, value in ((0, 0), (1, -1), (2, 2), (3, 4)):
            p = _simple(4, 4)
            p["previous"][row] = value
            with self.assertRaises(ValueError):
                estimate(p, 4, 0.2, 0.1, 0.9)
        p = _simple(4, 4)
        p["receipts"][0, 1] = 3
        with self.assertRaisesRegex(ValueError, "probe"):
            estimate(p, 4, 0.2, 0.1, 0.9)
        p = _simple(4, 4)
        p["previous"][2] = 0
        with self.assertRaisesRegex(ValueError, "delayed"):
            estimate(p, 4, 0, 0, 1)
