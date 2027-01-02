"""Audit R7972–7974 from R7945/48 development data and R7969 allocations."""

import unittest
from math import comb

import numpy as np
from rtm_repair_memotransfercheck_verify import _features, _posterior, _refit
from test_repair_memofield_results import confirm, get
from test_repair_memopersistregret_results import same


def gains(votes, posterior, slot, wrong):
    # Only a changed implementation can alter a vote. The replacement changes
    # the observed version v when the hidden truth equals (1-v) XOR wrong.
    gain = np.zeros_like(votes, dtype=float)
    flip = np.flip(votes, axis=3 + slot) - votes
    for h, b in np.ndindex(2, 2):
        truth = (1 - (h, b)[slot]) ^ wrong
        prob = posterior[:, None, None, h, b, truth]
        gain[..., h, b] = prob * (0.5 - truth) * flip[..., h, b]
    return gain


class AcceptedTransfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d, cls.x, cls.a, cls.y = map(get, (7966, 7969, 7972, 7973))
        cls.i, cls.j = np.indices((13, 13)).reshape(2, -1)
        cls.profile = np.where(abs(cls.i - cls.j) < 2, 1, 2 * (cls.i < cls.j))

    def test_development_fits(self):
        dev, z = get(7945), get(7948)
        weights = self.a["weights"]
        self.assertEqual(weights.shape, (3, 2, 2, 14))
        mass, posterior = _posterior()
        for reader in range(3):
            features = _features(dev, z, reader, self.profile)
            model, method = (reader, 0) if reader < 2 else (0, 8)
            votes = z["vote"][model, ..., method][self.profile].astype(float)
            for slot, wrong in np.ndindex(2, 2):
                target = gains(votes, posterior, slot, wrong)
                _refit(features, target, mass, weights[reader, slot, wrong])
        np.testing.assert_allclose(
            weights[:, 0, 0] - weights[:, 1, 0],
            self.d["weights"][:, 0],
            rtol=1e-10,
            atol=1e-10,
        )

    def test_all_tickets(self):
        same(self.x["profile"], self.profile)
        t = self.a["tickets"]
        self.assertEqual(t.shape, (2, 169, 13, 64, 2, 2, 2, 7, 2))
        np.testing.assert_array_equal(t[..., 2, :], 0)
        # Build each slot separately, including half allocations.
        decisions = []
        for reader, weights in enumerate(self.a["weights"]):
            f = _features(self.d, self.x, reader, self.profile)
            decisions.append(
                f @ weights[..., 1:].reshape(4, 13).T + weights[..., 0].ravel()
            )
        for slot, counts in enumerate((self.i, self.j)):

            def allocated(k, slot=slot):
                old = self.x["choice"][..., k]
                return 2 - old if slot else old

            own, ridge = allocated(0), allocated(4)
            for k in range(13):
                pred = np.stack(
                    [
                        (13 - k) * v[..., 2 * slot] + (k + 1) * v[..., 2 * slot + 1]
                        for v in decisions
                    ]
                )
                accept = pred > 14e-12
                audit = (counts > k)[:, None, None, None, None]
                actual = t[:, :, k, ..., slot]
                for rule, expected in (
                    (0, own * accept[:2]),
                    (1, own),
                    (3, own * audit),
                    (4, own * accept[2]),
                    (5, ridge * accept[2]),
                    (6, ridge * audit),
                ):
                    np.testing.assert_array_equal(actual[..., rule], expected)

    def test_acceptance_and_replay(self):
        old = get(7970)["groups"]
        g = self.y["groups"]
        self.assertEqual(g.shape, (2, 16, 5, 4, 17, 7))
        same(g[:, :, :, 0, :, 1], old[..., 0])
        for index in range(4):
            same(g[:, :, :, index, :, 2], old[..., 6])
        for k, v in get(7974).items():
            same(self.y[k], v)
        rates = self.y["acceptance"]
        same(self.a["error"], [0, 0.10, 0.25, 0.45])
        same(rates[..., 1], 1)
        same(rates[..., 2], 0)
        # Pool accepted tickets across tools and orders before averaging
        # over truths and three independent twelve-observation audits.
        ticket = self.a["tickets"].mean((3, 4)).sum(-1) / 2

        def counts(p):
            return np.array(
                [comb(12, i) * p**i * (1 - p) ** (12 - i) for i in range(13)]
            )

        third = np.stack([counts(p) for p in self.a["error"]])
        for index, (e, f) in enumerate(self.x["rates"]):
            old_audit = np.outer(counts(e), counts(f)).ravel()
            disagreement = e * (1 - f) + f * (1 - e)
            observed = (
                np.array(
                    [[1 - disagreement, disagreement], [disagreement, 1 - disagreement]]
                )
                / 2
            )
            expected = np.einsum(
                "makhbr,a,qk,hb->mqr", ticket, old_audit, third, observed, optimize=True
            )
            same(rates[:, index], expected)

    def test_holm_and_gates(self):
        y = self.y
        g = y["groups"]
        same(y["summary"], g.mean((1, 2, 3)))
        same(y["byError"], g.mean((1, 2)))
        guard = (g[:, :, :, -1, 0, 0] - g[:, :, :, -1, 0, 2]).mean((1, 2))
        same(guard, y["guard"])

        def contrasts(pairs, key, adjusted, threshold):
            delta = np.stack(
                [(g[..., 0, 0] - g[..., m, r]).mean((2, 3)) for m, r in pairs], -1
            )
            confirm(delta, y[adjusted])
            same(delta.mean(1), y[key])
            return ((delta.mean(1) >= threshold - 1e-12) & (y[adjusted] <= 0.05)).all(1)

        keep = contrasts([(0, r) for r in (1, 2, 3, 4)], "gain", "adjusted", 0.005) & (
            guard >= -0.01 - 1e-12
        )
        controls = [(m, 0) for m in (1, 2, 5, 6, 7, 8)] + [(8, 5), (8, 6)]
        direct = contrasts(controls, "lead", "againstDirect", 0.02)
        same(keep, y["keep"])
        same(direct, y["directPass"])
        same(keep & direct, y["superior"])
