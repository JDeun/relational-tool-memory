"""Causal, exhaustive checks of the switch posterior using fabricated streams."""

import unittest
from itertools import product

import numpy as np
from rtm_repair_memodayalarm_check import posterior


def _simple(length, streams=1):
    n = streams * length
    history = np.zeros((n, 8), dtype=int)
    history[:, 4] = 1
    return {
        "a": np.zeros((n, 4, 8), dtype=int),
        "h": history,
        "probes": np.tile([0, 1], (n, 1)),
        "receipts": np.zeros((n, 2), dtype=int),
        "item": np.full(n, 4),
        "previous": np.where(np.arange(n) % length, 1, -1),
    }


def _exhaustive(panel, t):
    """Enumerate regime paths independently for each observed prefix."""
    mass = np.zeros((t + 1, 2))
    for i in range(t + 1):
        a, h = panel["a"][i], panel["h"][i]
        for old, now, keep in product(range(4), range(4), range(2)):
            days = a[now].copy()
            p = 0.25 * (0.5 if old == now else 1 / 6)
            for sku in range(8):
                if a[old, sku] == h[sku]:
                    p *= 0.75
                else:
                    p /= 12
                    if keep:
                        days[sku] = h[sku]
            if not np.array_equal(days[panel["probes"][i]], panel["receipts"][i]):
                continue
            if i < t and days[panel["item"][i]] != panel["previous"][i + 1]:
                continue
            for regime in range(2):
                mass[i, regime] += p * (0.9 if keep == regime else 0.1)
    events = np.zeros(2)
    for path in product(range(2), repeat=t + 1):
        p = 0.5 * mass[0, path[0]]
        for i in range(1, t + 1):
            p *= (31 / 32 if path[i] == path[i - 1] else 1 / 32) * mass[i, path[i]]
        events[int(path[-1] != path[-2])] += p
    return events[1] / events.sum()


class DayAlarmCheck(unittest.TestCase):
    def test_exhaustive_prefix_paths(self):
        n = 6
        rng = np.random.default_rng(9595)
        p = _simple(n)
        p["a"] = rng.integers(4, size=(n, 4, 8))
        p["h"] = rng.integers(4, size=(n, 8))
        p["item"] = rng.integers(4, 8, size=n)
        p["probes"] = np.array([rng.permutation(4)[:2] for _ in range(n)])
        days = np.where(
            (p["a"][:, 2] != p["h"]) & (np.arange(n)[:, None] % 2 == 0),
            p["h"],
            p["a"][:, 1],
        )
        p["receipts"] = np.take_along_axis(days, p["probes"], axis=1)
        p["previous"][1:] = days[np.arange(n - 1), p["item"][:-1]]
        got = posterior(p, n)
        self.assertEqual(got.dtype, np.float64)
        np.testing.assert_allclose(
            got, [0] + [_exhaustive(p, t) for t in range(1, n)], atol=1e-13, rtol=0
        )

    def test_informative_current_probes_and_delayed_target(self):
        p = _simple(4, 2)
        p["h"][[1, 5], 0] = 1
        p["previous"][[2, 6]] = 0
        p["previous"][5] = 0
        expected = np.array(
            [
                0,
                0.82 / (0.82 + 31 * 0.18),
                1 / 32,
                1 / 32,
                0,
                0.18 / (0.18 + 31 * 0.82),
                1 / 32,
                1 / 32,
            ]
        )
        np.testing.assert_allclose(posterior(p, 4), expected, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(posterior(_simple(1, 3), 1), 0)

    def test_future_and_other_streams_do_not_leak(self):
        p = _simple(5, 2)
        p["h"][[2, 7], 0] = 1
        p["receipts"][[2, 7], 0] = 1
        original = posterior(p, 5)
        p["receipts"][2, 0] = 0
        p["previous"][3] = 0
        p["target"] = object()
        p["state"] = object()
        changed = posterior(p, 5)
        np.testing.assert_array_equal(changed[:2], original[:2])
        np.testing.assert_array_equal(changed[5:], original[5:])
        self.assertNotEqual(changed[2], original[2])

    def test_inconsistent_or_partial_inputs(self):
        for key, position, value in (
            ("previous", 0, 1),
            ("previous", 1, -1),
            ("previous", 1, 3),
            ("receipts", (0, 0), 1),
            ("probes", (0, 1), 0),
            ("item", 0, 3),
        ):
            p = _simple(4)
            p[key][position] = value
            with self.assertRaises(ValueError):
                posterior(p, 4)
        with self.assertRaises(ValueError):
            posterior(_simple(5), 3)
