"""Synthetic split decisions and audit-conditioned noise checks for R7973."""

import unittest
from math import comb
from unittest.mock import patch

import numpy as np
import rtm_repair_memotransferaccept_score as s


def example():
    i, j = np.indices((13, 13)).reshape(2, -1)
    k = np.arange(13)
    profile = np.where(i - j >= 2, 0, np.where(j - i >= 2, 2, 1))
    vote = np.zeros((2, 3, 64, 2, 2, 2, 17), np.int8)
    vote[..., 0] = (1 - 2 * np.arange(2))[:, None]
    vote[..., 8] = 1 - 2 * np.arange(2)
    c = np.ones((2, 169, 64, 2, 2, 2, 6), np.int8)
    c[..., 4] = 0
    x = {"profile": profile, "vote": vote, "choice": c, "rates": s.RATES.copy()}
    # The primary allocation splits the tickets, ridge always checks recent.
    # Readers follow the past (internal) or recent (ridge) slot respectively.
    e, f = s.RATES.T
    g = np.full((2, 16, 5, 17, 7), 0.5)
    g[..., 0, 0] = 1 - e / 2
    g[..., 8, 0] = 1 - f / 2
    g[..., 0, 6] = 1 - e
    g[..., 8, 6] = 1 - f
    b = {"groups": g, "returns": np.arange(64 * 4).reshape(64, 2, 2)}
    t = np.zeros((2, 169, 13, 64, 2, 2, 2, 7, 2), np.int8)
    t[:, :, 0, ..., 0, 0] = 1
    t[..., 1, :] = 1
    t[..., 3, 0] = (i[:, None] > k)[:, :, None, None, None, None]
    t[..., 3, 1] = (j[:, None] > k)[:, :, None, None, None, None]
    t[..., 4, 1] = 1
    t[..., 5, 1] = 2
    t[..., 6, 1] = 2 * t[..., 3, 1]
    return x, b, {"tickets": t, "error": s.ERROR.copy()}


def audit(rate):
    return np.array([comb(12, i) * rate**i * (1 - rate) ** (12 - i) for i in range(13)])


class Acceptance(unittest.TestCase):
    def test_partial_acceptance(self):
        x, b, a = example()
        y = s.evaluate(x, b, a)
        self.assertEqual(y["groups"].shape, (2, 16, 5, 4, 17, 7))
        self.assertEqual(y["acceptance"].shape, (2, 5, 4, 7))
        self.assertEqual(y["summary"].shape, (2, 17, 7))
        self.assertEqual(y["byError"].shape, (2, 4, 17, 7))
        self.assertEqual(y["adjusted"].shape, (2, 4))
        self.assertEqual(y["againstDirect"].shape, (2, 8))
        for r, (e, f) in enumerate(s.RATES):
            for u, q in enumerate(s.ERROR):
                past, recent = [
                    np.tril(np.outer(audit(rate), audit(q)), -1).sum()
                    for rate in (e, f)
                ]
                accepted = (1 - q) ** 12 / 2
                for m in range(2):
                    np.testing.assert_allclose(
                        y["acceptance"][m, r, u],
                        [accepted, 1, 0, (past + recent) / 2, 0.5, 1, recent],
                        atol=1e-12,
                        rtol=0,
                    )
                    g = y["groups"][m, 6, r, u]
                    np.testing.assert_allclose(
                        g[0],
                        (1 - e)
                        + (e - q) * np.array([accepted, 0.5, 0, past / 2, 0, 0, 0]),
                        atol=1e-12,
                        rtol=0,
                    )
                    np.testing.assert_allclose(
                        g[8],
                        (1 - f)
                        + (f - q) * np.array([0, 0.5, 0, recent / 2, 0.5, 1, recent]),
                        atol=1e-12,
                        rtol=0,
                    )
        v = y["summary"]
        np.testing.assert_allclose(
            y["lead"][:, 6:], v[:, 0, :1] - v[:, 8, 5:7], atol=1e-12
        )
        np.testing.assert_allclose(y["gain"], v[:, 0, :1] - v[:, 0, 1:5], atol=1e-12)
        np.testing.assert_allclose(
            y["guard"], (s.RATES[:, 0].mean() - 0.45) * 0.55**12 / 2, atol=1e-12
        )
        np.testing.assert_array_equal(y["keep"], False)
        np.testing.assert_array_equal(y["superior"], False)

    def test_acceptance_depends_on_old_observation(self):
        x, b, a = example()
        # Model 0 accepts the past ticket only when the two observed versions
        # disagree. Conditioning on a corrected version would change the mass.
        a["tickets"][0, ..., 0, 0] = np.array([[0, 1], [1, 0]])
        g, rate = s.outcomes(x, b, a)
        for r, (e, f) in enumerate(s.RATES):
            disagree = e * (1 - f) + (1 - e) * f
            np.testing.assert_allclose(rate[0, r, :, 0], disagree / 2, atol=1e-12)
            np.testing.assert_allclose(
                g[0, 1, r, :, 0, 0],
                1 - e + (e * (1 - f) - s.ERROR * disagree) / 2,
                atol=1e-12,
            )
        self.assertFalse(np.allclose(rate[0], rate[1]))

    def test_corrupted_input(self):
        x, b, a = example()
        t = a["tickets"]
        t.flat[0] = -1
        with self.assertRaises(ValueError):
            s.evaluate(x, b, a)
        t.flat[0] = 2
        with self.assertRaises(ValueError):
            s.evaluate(x, b, a)
        t.flat[0] = 1
        t[0, 0, 0, 0, 0, 0, 0, 5, 1] = 1
        with self.assertRaisesRegex(ValueError, "assigned ticket"):
            s.evaluate(x, b, a)
        t[0, 0, 0, 0, 0, 0, 0, 5, 1] = 2
        b["returns"][0, 0] = 0
        with self.assertRaisesRegex(ValueError, "collision"):
            s.evaluate(x, b, a)
        b["returns"][0, 0] = [0, 1]
        b["groups"][0, 0, 0, 0, 6] += 0.1
        with self.assertRaises(AssertionError):
            s.evaluate(x, b, a)

    def test_report(self):
        pins = {7969: "choice", 7970: "saved", 7972: s.LOCK}
        values = dict(zip(pins.values(), example(), strict=True))
        with (
            patch.dict(s.PINS, pins),
            patch.object(s.io, "load", side_effect=lambda path, pin: values[pin]),
        ):
            meta, y = s.report()
            self.assertEqual(meta["sources"], list(pins.values()))
            self.assertEqual(meta["run"], 7973)
            np.testing.assert_array_equal(y["acceptance"][..., 2], 0)
            s.PINS[7972] = "modified"
            with self.assertRaisesRegex(ValueError, "Changed acceptance"):
                s.report()
