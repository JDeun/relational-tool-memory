"""Identifier predictor symmetry, blocked development and oblivious query checks."""

import unittest

import numpy as np
import rtm_identifier_data as data
import rtm_identifier_predict as ip


class TestIdentifierPredict(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(70)
        self.order = data.orders()
        self.display = data.old.orders()[1]
        x = rng.normal(size=(112, 7))
        records = rng.normal(size=(168, 7))
        self.text = {"ids": rng.integers(168, size=(112, 3)), "devNotes": np.arange(64)}
        self.e, self.r = ip.ridge.binding.writes(
            x, records, self.text["ids"], self.text["devNotes"]
        )
        h = rng.normal(size=(8, 112, 7))
        bad = rng.normal(size=h.shape)
        bad[::2] = h[::2]
        logits = rng.normal(size=(8, 112, 2))
        self.v = {
            "e": self.e,
            "r": self.r,
            "h": h,
            "badH": bad,
            "mlpInput": x,
            "record_mlpInput": records,
            "logits": logits,
            "queryLogits": logits[0],
            "direct_logits": rng.normal(size=(224, 2)),
            "table_logits": rng.normal(size=(224, 2)),
        }

    def score(self, y=ip.Y):
        return ip.evidence(self.text, self.v, self.order, self.display, y)

    def test_exchange_addresses(self):
        scores, blind = self.score()
        a, b, c = self.order
        self.order = (a, 1 - b, c)
        self.v["h"], self.v["badH"] = self.v["badH"], self.v["h"]
        self.v["r"] = -self.v["r"]
        self.text["ids"][:, 1:] = self.text["ids"][:, 1:][:, ::-1].copy()
        check, other = self.score()
        np.testing.assert_allclose(check, scores, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(other, blind)

    def test_held_does_not_calibrate(self):
        base, b = self.score()
        actual = ip.calibrate(base, b)
        base[:, 64:] *= -2
        new = ip.calibrate(base, b)
        for k in ("cv", "weight", "blendCV", "scale", "dev"):
            np.testing.assert_array_equal(actual[k], new[k])
        y = ip.Y.copy()
        y[8:12] = ~y[8:12]
        other, _ = self.score(y)
        np.testing.assert_allclose(base[:, 8:12], other[:, 8:12], rtol=0, atol=1e-12)
        with self.assertRaises(ValueError):
            self.score(np.r_[ip.Y, True])

    def test_unseen_queries_and_gates(self):
        v = ip.calibrate(*self.score())
        p = v["prob"]
        blind = ip.ARMS.index("blind")
        informed = np.arange(len(p)) != blind
        np.testing.assert_allclose(p[informed].sum(1), 1)
        np.testing.assert_array_equal(p[blind, 0], p[blind, 1])
        out = ip.schedules(p)
        self.assertTrue((out["mask"].sum(-1) <= 12).all())
        self.assertFalse(out["mask"][blind].any())
        np.testing.assert_array_equal(out["mask"].sum(-1), out["uncertain"].sum(-1))
        self.assertTrue(np.all(out["gain"][out["mask"]] > 0.04))
        np.testing.assert_array_equal(out["mask"][:, 0], out["mask"][:, 1])
        np.testing.assert_array_equal(out["order"][:, 0], out["order"][:, 1])

    def test_outer_matches_explicit_product(self):
        scores, _ = self.score()
        one, flip, _ = self.order
        lifted = (self.e[:, :, None] * self.r[:, None, :]).reshape(112, -1)
        ref = ip.fit(ip.aligned(lifted, one, flip), ip.Y)
        np.testing.assert_allclose(
            ref, scores[ip.FEATURES.index("outer")], rtol=0, atol=1e-12
        )
