"""Regression audit for the pinned single-check transfer experiment R7966–7971."""

import unittest
from math import comb

import numpy as np
from test_repair_memofield_results import confirm, get
from test_repair_memopersistregret_results import same


def sign(value):
    return np.where(abs(value) <= 1e-12, 0, np.sign(value))


def displayed(scores):
    gap = scores[..., 0].astype(float) - scores[..., 1].astype(float)
    return sign((gap[..., 0] - gap[..., 1]) / 2)


def references(vote, mix, rates):
    """Enumerate no check and uniform old/recent replacement separately."""
    total = np.zeros((2, 64, 2, 17, 2))
    e, f = rates
    for truth, old, new in np.ndindex(2, 2, 2):
        prob = (e if old != truth else 1 - e) * (f if new != truth else 1 - f) / 2
        for profile, share in enumerate(mix):
            credit = 0.5 + (0.5 - truth) * vote[:, profile]
            total[..., 0] += share * prob * credit[..., old, new, :]
            total[..., 1] += (
                share
                * prob
                * (credit[..., truth, new, :] + credit[..., old, truth, :])
                / 2
            )
    return total.reshape(2, 16, 4, 2, 17, 2).mean((2, 3))


class TransferResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d, cls.x, cls.y = map(get, (7966, 7969, 7970))

    def test_frozen_allocation(self):
        d, x, y = self.d, self.x, self.y
        same(x["coef"], get(7948)["coef"])
        same(y["returns"], d["runs"][:, :2, 1:].astype(np.int64))
        same(x["vote"], sign(x["margins"]))
        c = x["choice"]
        self.assertEqual(c.shape, (2, 169, 64, 2, 2, 2, 6))
        self.assertTrue(np.isin(c, (0, 1, 2)).all())
        np.testing.assert_array_equal(c[..., 1], 1)
        same(c[0, ..., 4:], c[1, ..., 4:])
        for profile in range(3):
            for neutral, active in ((9, 0), (10, 8)):
                same(x["vote"][:, profile, ..., neutral], x["vote"][:, 1, ..., active])
        for n, (i, j) in enumerate(np.ndindex(13, 13)):
            profile = 1 if abs(i - j) < 2 else 2 * int(i < j)
            self.assertEqual(x["profile"][n], profile)
            m = x["margins"][:, profile]
            old = abs(m[..., 0] - m[..., 14]) * ((i + 1) / 14)
            new = abs(m[..., 0] - m[..., 15]) * ((j + 1) / 14)
            same(c[:, n, ..., 2], 1 + sign(old - new))

    def test_reference_scores(self):
        x, g = self.x, self.y["groups"]

        def counts(p):
            return [comb(12, k) * p**k * (1 - p) ** (12 - k) for k in range(13)]

        for n, (old, new) in enumerate(x["rates"]):
            joint = np.outer(counts(old), counts(new))
            mix = np.array([np.tril(joint, -2).sum(), 0, np.triu(joint, 2).sum()])
            mix[1] = 1 - mix.sum()
            same(x["mix"][n], mix)
            expected = references(x["vote"], mix, (old, new))
            same(np.take(g[:, :, n], (6, 1), axis=-1), expected)
        # The same arithmetic reader with the same allocation cannot depend on the backbone.
        for method in (8, 10, 11, 12, 13):
            same(
                g[0, :, :, method, :][..., [1, 4, 5, 6]],
                g[1, :, :, method, :][..., [1, 4, 5, 6]],
            )

    def test_live_and_restored(self):
        for model, n in enumerate((7967, 7968)):
            r = get(n)
            internal = r["logits"][..., 0, :]
            same(displayed(internal), self.x["vote"][model, ..., 0])
            clean = np.stack((internal[:, :, :, 0, 0], internal[:, :, :, 1, 1]), axis=3)
            for key, expected in (
                ("live", internal),
                ("restored", clean),
                ("restoredCheck", clean),
            ):
                actual = r[key].reshape(expected.shape)
                np.testing.assert_allclose(actual, expected, rtol=0, atol=0.003)
                same(displayed(actual), displayed(expected))

    def test_contrasts_and_gates(self):
        y = self.y
        for key, values in get(7971).items():
            same(y[key], values)
        g = y["groups"]
        self.assertEqual(g.shape, (2, 16, 5, 17, 7))
        same(y["summary"], g.mean((1, 2)))
        main = g[..., 0, 0]

        def contrasts(pairs, key, adj, limit):
            delta = np.stack([(main - g[..., m, c]).mean(2) for m, c in pairs], -1)
            same(y[key], delta.mean(1))
            confirm(delta, y[adj])
            return ((delta.mean(1) >= limit - 1e-12) & (y[adj] <= 0.05)).all(1)

        signal = contrasts([(0, 1)], "vsRandom", "againstRandom", 0.005)
        extra = contrasts([(0, i) for i in (2, 3, 4, 5)], "gain", "adjusted", 0.005)
        controls = [(i, 0) for i in (1, 2, 5, 6, 7, 8)] + [(8, 4), (8, 5)]
        direct = contrasts(controls, "lead", "againstDirect", 0.02)
        contrasts(
            [(i, 0) for i in (9, 14, 15, 16)], "diagnostic", "againstDiagnostic", 0
        )
        control = np.stack([get(n)["control"] for n in (7967, 7968)])
        self.assertEqual(control.shape, (2, 3, 2, 120, 4))
        np.testing.assert_array_equal(control[..., 0], 0)
        kl = control[..., 1].mean(-1)
        changed = (control[..., 2] != control[..., 3]).mean(-1)
        same(y["kl"], kl)
        same(y["changed"], changed)
        ok = ((kl <= 0.02) & (changed <= 0.05)).all((1, 2))
        same(y["preserved"], ok)
        same(y["signal"], signal)
        same(y["keep"], signal & extra)
        same(y["directPass"], direct)
        same(y["superior"], signal & extra & direct & ok)
