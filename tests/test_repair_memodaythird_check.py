"""Third-query tests on artificial orders only."""

import unittest
from itertools import product

import numpy as np
from rtm_repair_memodaythird_check import check, joint


def _synthetic(length=5):
    """The requested day is exactly the keep bit. SKU 3 sometimes reveals it."""
    streams = 8
    n = length * streams
    h = np.zeros((n, 8), dtype=int)
    h[:, 4] = 1
    h[1 * length : 3 * length, 3] = 1
    previous = np.where(np.arange(n) % length == 0, -1, 1)
    previous[5 * length + 1 : 6 * length : 2] = 0
    panel = {
        "a": np.zeros((n, 4, 8), dtype=int),
        "h": h,
        "probes": np.tile([1, 0], (n, 1)),
        "receipts": np.zeros((n, 2), dtype=int),
        "item": np.full(n, 4),
        "previous": previous,
    }
    # No information in either prior probe. Each delayed target reveals
    # retention, multiplying regime odds by 9 or 1/9 before transition.
    prob = np.zeros(n)
    for start in range(0, n, length):
        odds = 1.0
        prob[start] = 0.5
        for i in range(start + 1, start + length):
            odds *= 9 if previous[i] else 1 / 9
            odds = (31 * odds + 1) / (odds + 31)
            prob[i] = (0.1 + 0.9 * odds) / (1 + odds)
    uncertainty = np.round(np.minimum(prob, 1 - prob), 12)
    gain = h[:, 3] * uncertainty
    selected = np.zeros((3, n), dtype=bool)
    for first in (0, 4):
        for t in range(length):
            rows = [(first + j) * length + t for j in range(4)]
            selected[0, max(rows, key=gain.__getitem__)] = True
            selected[1, max(rows, key=uncertainty.__getitem__)] = True
            selected[2, rows[t % 4]] = True
    return (
        panel,
        {
            "sku": np.where(h[:, 3], 3, 2).astype(np.int64),
            "gain": gain,
            "uncertainty": uncertainty,
            "selected": selected,
        },
        prob,
    )


class DayThirdCheck(unittest.TestCase):
    def test_joint_by_enumeration(self):
        rng = np.random.default_rng(312)
        n = 12
        a = rng.integers(4, size=(n, 4, 8))
        h = rng.integers(4, size=(n, 8))
        item = rng.integers(4, 8, size=n)
        probes = np.array([rng.permutation(4)[:2] for _ in range(n)])
        receipts = np.take_along_axis(a[:, 2], probes, axis=1)
        p = {"a": a, "h": h, "probes": probes, "receipts": receipts, "item": item}
        prior = np.linspace(0, 1, n)
        got = joint(p, prior, 0.03, 0.8)
        ref = np.zeros((n, 4, 4, 4))
        for i in range(n):
            for regime, old, now, keep in product(
                range(2), range(4), range(4), range(2)
            ):
                w = (prior[i] if regime else 1 - prior[i]) / 4
                w *= 0.5 if old == now else 1 / 6
                retain = 0.8 if regime else 0.03
                w *= retain if keep else 1 - retain
                days = a[i, now].copy()
                for sku in range(8):
                    if a[i, old, sku] == h[i, sku]:
                        w *= 0.75
                    else:
                        w /= 12
                        if keep:
                            days[sku] = h[i, sku]
                if np.array_equal(days[probes[i]], receipts[i]):
                    for sku in range(4):
                        ref[i, sku, days[sku], days[item[i]]] += w
        ref /= ref.sum(axis=(2, 3), keepdims=True)
        self.assertEqual(got.dtype, np.float64)
        np.testing.assert_allclose(got, ref, rtol=0, atol=1e-14)

    def test_budget_ties_and_delayed_information(self):
        panel, plan, prob = _synthetic()
        panel.update(target=object(), state=object(), third=object())
        mass = check(panel, plan, length=5)
        np.testing.assert_allclose(mass[:, 3, :, 1].sum(1), prob, rtol=0, atol=1e-14)
        self.assertTrue(plan["selected"][0, 5])
        self.assertTrue(plan["selected"][1, 0])
        self.assertTrue(plan["selected"][2, 4])
        self.assertTrue(plan["selected"][2, 24])
        np.testing.assert_array_equal(plan["selected"].reshape(3, 2, 4, 5).sum(2), 1)

    def test_reject_plan_changes(self):
        panel, plan, _ = _synthetic()
        for key in plan:
            changed = plan[key].copy()
            if key == "selected":
                changed[0, [0, 5]] ^= True
            else:
                changed[0] += 1
            with self.subTest(key=key), self.assertRaises(AssertionError):
                check(panel, {**plan, key: changed}, length=5)
        with self.assertRaises(ValueError):
            check(panel, plan, length=4)
        panel["previous"][0] = 1
        with self.assertRaises(ValueError):
            check(panel, plan, length=5)

    def test_impossible_evidence_and_prior(self):
        p, _, prob = _synthetic()
        with self.assertRaises(ValueError):
            joint(p, prob * np.nan, 0.1, 0.9)
        p["receipts"][0] = 3
        with self.assertRaises(ValueError):
            joint(p, prob, 0.1, 0.9)
