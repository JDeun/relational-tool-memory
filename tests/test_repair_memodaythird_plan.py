"""Synthetic checks of a causal third diagnostic and its shared budget."""

import unittest
from itertools import product

import numpy as np
from rtm_repair_memodayflow_bayes import estimate
from rtm_repair_memodaythird_plan import joint, plan


def _panel(length, streams=8):
    n = streams * length
    return {
        "a": np.zeros((n, 4, 8), dtype=np.int64),
        "h": np.zeros((n, 8), dtype=np.int64),
        "item": np.full(n, 4),
        "probes": np.tile([1, 0], (n, 1)),
        "receipts": np.zeros((n, 2), dtype=np.int64),
        "previous": np.where(np.arange(n) % length, 0, -1),
    }


def _enumerate(panel, row, prior):
    a, h = panel["a"][row], panel["h"][row]
    out = np.zeros((4, 4, 4))
    for old, now, regime, keep in product(range(4), range(4), range(2), range(2)):
        p = (1 / 2 if old == now else 1 / 6) / 4
        p *= (1 - prior, prior)[regime]
        rate = (0.1, 0.9)[regime]
        p *= rate if keep else 1 - rate
        days = a[now].copy()
        for i in range(8):
            if h[i] == a[old, i]:
                p *= 0.75
            else:
                p /= 12
                if keep:
                    days[i] = h[i]
        if np.array_equal(days[panel["probes"][row]], panel["receipts"][row]):
            for i in range(4):
                out[i, days[i], days[panel["item"][row]]] += p
    return out / out[0].sum()


class DayThirdPlan(unittest.TestCase):
    def test_joint_and_forecast_agree_with_exhaustive_worlds(self):
        panel = _panel(4, 4)
        rng = np.random.default_rng(151)
        n = len(panel["item"])
        a = panel["a"] = rng.integers(4, size=(n, 4, 8))
        h = panel["h"] = rng.integers(4, size=(n, 8))
        panel["item"] = rng.integers(4, 8, size=n)
        panel["probes"] = np.array([rng.permutation(4)[:2] for _ in range(n)])
        days = np.where((np.arange(n)[:, None] % 2 == 0) & (a[:, 1] != h), h, a[:, 2])
        panel["receipts"] = np.take_along_axis(days, panel["probes"], axis=1)
        prev = panel["previous"].reshape(4, 4)
        prev[:, 1:] = days[np.arange(n), panel["item"]].reshape(4, 4)[:, :-1]
        f = estimate(panel, 4, 1 / 32, 0.1, 0.9)
        actual = joint(panel, f["prior"], 0.1, 0.9)
        self.assertEqual(actual.shape, (16, 4, 4, 4))
        self.assertEqual(actual.dtype, np.float64)
        planned = plan(panel, 4)
        for i, p in enumerate(f["prior"]):
            expected = _enumerate(panel, i, p)
            np.testing.assert_allclose(actual[i], expected, atol=1e-14, rtol=0)
            for sku in range(4):
                np.testing.assert_allclose(
                    actual[i, sku].sum(0), f["filter"][i], atol=1e-14
                )
            options = [k for k in range(4) if k not in panel["probes"][i]]
            best = max(
                round(expected[k].max(1).sum() - f["filter"][i].max(), 12)
                for k in options
            )
            self.assertIn(planned["sku"][i], options)
            self.assertAlmostEqual(planned["gain"][i], best, places=12)

    def test_simultaneous_groups_and_different_allocation_policies(self):
        panel = _panel(1)
        # Every target is uncertain. Only streams 1, 2 and 7 have a remaining
        # probe that shares the target exception, with a tie on stream 1.
        panel["h"][:, 4] = 1
        panel["h"][[1, 2, 7], 3] = 1
        panel["h"][1, 2] = 1
        z = plan(panel, 1)
        np.testing.assert_array_equal(z["sku"], [2, 2, 3, 2, 2, 2, 2, 3])
        np.testing.assert_array_equal(z["gain"], [0, 0.5, 0.5, 0, 0, 0, 0, 0.5])
        np.testing.assert_array_equal(z["uncertainty"], np.full(8, 0.5))
        self.assertEqual(z["selected"].dtype, np.bool_)
        for selected, expected in zip(
            z["selected"], ([1, 7], [0, 4], [0, 4]), strict=True
        ):
            np.testing.assert_array_equal(np.flatnonzero(selected), expected)

    def test_round_robin_and_causal_prefix(self):
        panel = _panel(9)
        panel["h"][:, 2:5] = 1
        original = plan(panel, 9)
        marked = original["selected"].reshape(3, 2, 4, 9)
        np.testing.assert_array_equal(marked.sum(2), np.ones((3, 2, 9)))
        np.testing.assert_array_equal(marked[:2, :, 0], np.ones((2, 2, 9)))
        np.testing.assert_array_equal(
            marked[2].argmax(1), np.tile(np.arange(9) % 4, (2, 1))
        )
        panel["previous"][5] = 1
        panel["target"] = object()
        changed = plan(panel, 9)
        self.assertNotEqual(original["gain"][5], changed["gain"][5])
        short = {
            k: v.reshape(8, 9, *v.shape[1:])[:, :5].reshape(40, *v.shape[1:])
            for k, v in panel.items()
            if k != "target"
        }
        prefix = plan(short, 5)
        for key in original:
            rows = np.arange(72) % 9 < 5
            np.testing.assert_array_equal(
                original[key][..., rows], changed[key][..., rows]
            )
            np.testing.assert_array_equal(prefix[key], changed[key][..., rows])

    def test_contradictory_and_malformed_inputs(self):
        with self.assertRaisesRegex(ValueError, "four complete"):
            plan(_panel(3, 5), 3)
        panel = _panel(1)
        for bad in (np.full(8, np.nan), np.ones(9), np.full(8, 1.01)):
            with self.assertRaises(ValueError):
                joint(panel, bad, 0.1, 0.9)
        panel["receipts"][0, 0] = 2
        with self.assertRaisesRegex(ValueError, "Impossible"):
            joint(panel, np.zeros(8), 0.1, 0.9)
