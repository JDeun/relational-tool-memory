"""Check scoring, post-correction gate recomputation and adjusted contrasts."""

import unittest
from math import comb
from unittest.mock import patch

import numpy as np
import rtm_repair_memogatelearn_score as s


def example():
    i, j = np.indices((13, 13)).reshape(2, -1)
    vote = np.zeros((2, 3, 64, 2, 2, 2, 17), np.int8)
    h, b = np.indices((2, 2))
    vote[..., 0] = 1 - 2 * h
    vote[..., 14] = -vote[..., 0]
    vote[..., 15] = 0
    vote[..., 8] = 1 - 2 * b
    vote[..., 11] = 0
    vote[..., 12] = -vote[..., 8]
    # Primary flips only on disagreement, so it follows the recent
    # observation even when a check changes disagreement to agreement.
    act = np.zeros((3, 169, 64, 2, 2, 2, 3), np.int8)
    act[0, ..., 0] = h != b
    act[1, ..., 0] = 2
    act[2, ..., 0] = 2 * (h != b)
    act[..., 1] = 1
    act[..., 2] = 2
    return {
        "vote": vote,
        "rates": s.RATES,
        "profile": np.where(i - j >= 2, 0, np.where(j - i >= 2, 2, 1)),
    }, {"actions": act}


def counts(rate):
    return [comb(12, k) * rate**k * (1 - rate) ** (12 - k) for k in range(13)]


class GateLearn(unittest.TestCase):
    def test_recompute(self):
        x, a = example()
        g, freq = s.outcomes(x, a)
        self.assertEqual(g.shape, (2, 16, 5, 2, 19))
        self.assertEqual(freq.shape, (3, 5, 2, 3, 3))
        for r, (e, f) in enumerate(s.RATES):
            for check, disagree in enumerate((e * (1 - f) + f * (1 - e), (e + f) / 2)):
                old = e / (1 + check)
                recent = f / (1 + check)
                np.testing.assert_allclose(
                    freq[0, r, check, 0], [1 - disagree, disagree, 0], atol=1e-12
                )
                np.testing.assert_allclose(
                    freq[2, r, check, 0], [1 - disagree, 0, disagree], atol=1e-12
                )
                np.testing.assert_allclose(g[0, :, r, check, 0], 1 - recent, atol=1e-12)
                np.testing.assert_allclose(g[1, :, r, check, 0], 0.5, atol=1e-12)
                row = g[0, 0, r, check]
                np.testing.assert_allclose(
                    row[[1, 2, 3, 5, 6]], [1 - old, old, 0.5, old, 0.5]
                )
                np.testing.assert_allclose(row[7:12], 0.5)
                np.testing.assert_allclose(
                    row[12:18], [1 - recent, 1 - old, 0.5, recent, 0.5, recent]
                )
                internal = ridge = 0
                for i, pi in enumerate(counts(e)):
                    for j, pj in enumerate(counts(f)):
                        internal += (
                            pi
                            * pj
                            * (old if i >= j + 2 else 0.5 if j >= i + 2 else 1 - old)
                        )
                        ridge += (
                            pi
                            * pj
                            * (
                                0.5
                                if i >= j + 2
                                else recent
                                if j >= i + 2
                                else 1 - recent
                            )
                        )
                np.testing.assert_allclose(row[[4, 18]], [internal, ridge], atol=1e-12)

    def test_metrics_and_guard(self):
        x, a = example()
        # Always choosing a correctable past record beats a neutral full
        # vote, but a fixed suppression ties the primary.
        x["vote"][..., 14] = x["vote"][..., 0]
        x["vote"][..., 0] = 0
        a["actions"][:2, ..., 0] = 1
        y = s.evaluate(x, a)
        self.assertEqual(y["summary"].shape, (2, 2, 19))
        self.assertEqual(y["gain"].shape, (2, 5))
        self.assertEqual(y["lead"].shape, (2, 12))
        for k in ("vsFull", "againstFull", "guard", "againstChecked"):
            self.assertEqual(y[k].shape, (2, 1))
        np.testing.assert_allclose(y["vsFull"], 0.5 - s.RATES[:, 0].mean())
        np.testing.assert_allclose(y["guard"], 0.5 - s.RATES[:, 0].mean() / 2)
        np.testing.assert_allclose(y["againstFull"], 4 / 65536)
        np.testing.assert_allclose(y["againstChecked"], 4 / 65536)
        np.testing.assert_array_equal(y["signal"], True)
        np.testing.assert_array_equal(y["keep"], False)
        np.testing.assert_array_equal(y["superior"], False)
        m = y["summary"][:, 0]
        np.testing.assert_allclose(y["gain"], m[:, :1] - m[:, 2:7], atol=1e-12)
        np.testing.assert_allclose(y["lead"], m[:, :1] - m[:, 7:], atol=1e-12)

    def test_invalid(self):
        x, a = example()
        a["actions"].flat[0] = 3
        with self.assertRaises(ValueError):
            s.evaluate(x, a)
        a["actions"].flat[0] = 0
        x["vote"].flat[0] = -2
        with self.assertRaises(ValueError):
            s.evaluate(x, a)
        x["vote"].flat[0] = 1
        x["profile"][0] = 2
        with self.assertRaises(AssertionError):
            s.evaluate(x, a)

    def test_report(self):
        pins = {7969: "input", 7978: s.LOCK}
        values = dict(zip(pins.values(), example(), strict=True))
        with (
            patch.dict(s.PINS, pins),
            patch.object(s.io, "load", side_effect=lambda path, pin: values[pin]),
        ):
            meta, _ = s.report()
            self.assertEqual(meta["sources"], list(pins.values()))
            self.assertEqual(meta["run"], 7979)
            s.PINS[7978] = "modified"
            with self.assertRaisesRegex(ValueError, "Changed suppression"):
                s.report()
