"""No report or evaluation labels may choose an exemplar score fit."""

import unittest

import numpy as np
import rtm_exemplar_fit as f


def fixture(seed=3):
    gen = np.random.default_rng(seed)
    x = {
        k: gen.normal(size=(40, *shape))
        for k, shape in (
            ("mlpInput", (4, 2, 8)),
            ("errorH", (2, 8)),
            ("noteH", (4, 8)),
            ("logits", (4, 2, 2)),
        )
    }
    x["notes"] = np.tile(["abcd", "abcdef", "ghi", "ghijk"], (40, 1))
    tail = gen.normal(size=(40, 4, 2, 3, 2, 5, 2))
    tail[..., 4, :] = x["logits"][:, f.OTHER][:, :, None]
    y = f.HYP[gen.integers(0, 6, size=16)].astype(bool)
    return x, tail, y


class ExemplarFit(unittest.TestCase):
    def test_scale_and_fit_use_only_development(self):
        x, t, y = fixture()
        z = f.features(x, t)
        v = f.predict(z, y)
        z[16:] *= -2
        w = f.predict(z, y)
        for key in ("coef", "rms", "validation", "choice"):
            np.testing.assert_array_equal(v[key], w[key])
        p = v["prob"]
        self.assertEqual(p.shape, (10, 3, 24, 4, 2, 3))
        np.testing.assert_allclose(p[:9, 0, :, :, 0].sum(-1), 1, atol=1e-14)
        np.testing.assert_allclose(p[:9, 0, :, :, 1].sum(-1), 2, atol=1e-14)
        np.testing.assert_allclose(p[8, 0, :, :, 0], 1 / 3)
        np.testing.assert_allclose(p[8, 1, :, :, 0], 1.25 / 3)
        np.testing.assert_array_equal(p[:, 2], np.broadcast_to(p[-1, 0], p[:, 2].shape))

    def test_feature_order_and_causal_isolation(self):
        x, t, _ = fixture()
        z = f.features(x, t)
        self.assertEqual(z.shape, (40, 4, 2, 6, 11))
        t[3, 2, 1, 1, 1, 0, 1] += 3
        delta = f.features(x, t) - z
        expected = np.zeros_like(z)
        expected[3, 2, 1, :, 5] = 1.5 * f.SIGN[:, f.OTHER[2, 1]]
        np.testing.assert_allclose(delta, expected, rtol=0, atol=1e-14)
        for a in (1, 2, 3, 4, 5, 6, 7, 8):
            self.assertFalse(np.any(f.select(delta, a)))
        t[3, 2, 1, 1, 1, 4, 1] += 3
        with self.assertRaises(ValueError):
            f.features(x, t)

    def test_permute_choices_and_report(self):
        x, t, y = fixture()
        u = f.predict(f.features(x, t), y)
        for k in ("mlpInput", "logits"):
            x[k] = x[k][:, :, ::-1]
        x["errorH"] = x["errorH"][:, ::-1]
        v = f.predict(f.features(x, t[:, :, ::-1, :, ::-1]), ~y)
        np.testing.assert_allclose(
            u["prob"], 1 - v["prob"][..., ::-1, :], atol=1e-11, rtol=0
        )
