"""Synthetic role-pair counts, downstream preservation and template sampling."""

import unittest

import numpy as np
from rtm_repair_memobindroles_metrics import metrics


def _data():
    idx = np.arange(128)
    allow = np.zeros((128, 2, 2, 5), bool)
    allow[:, :, 1, 0] = True
    allow[:, 0, 1, 1] = True
    allow[:, :, :, 2:4] = True
    target = idx % 2
    active = np.broadcast_to(target[:, None, None], (128, 2, 2)).astype(bool)
    return {
        "allow": allow,
        "template": idx % 64 % 12,
        "language": idx // 64,
        "base": ~active,
        "active": active,
        "target": target,
        "top": np.tile([1, 2], (128, 2, 1)),
        "kl": np.full((128, 2), 0.03),
        "general": np.zeros(120, bool),
        "ordinary_top": np.tile([1, 2], (120, 1)),
        "ordinary_kl": np.full(120, 0.1),
    }


class BindRolesTest(unittest.TestCase):
    def test_pair_counts_and_both_orders(self):
        d = _data()
        z = metrics(**d)
        counts = np.array(
            [
                [256, 256, 256, 128],
                [128, 256, 128, 0],
                [256, 0, 0, 0],
                [256, 0, 0, 0],
                [0, 256, 0, 0],
            ]
        )
        eq = np.testing.assert_array_equal
        eq(z["counts"], counts)
        eq(z["byLanguage"], np.stack([counts // 2] * 2))
        eq(z["byTemplate"].sum(axis=0), counts)
        eq(z["byTemplate"][:, 0, 3], [12] * 4 + [10] * 8)
        eq(z["correct"], [256, 128, 256, 256, 0])
        eq(z["lost"], [0, 128, 0, 0, 256])
        eq(z["changes"], [0, 0, 256, 256, 0])
        np.testing.assert_allclose(z["kl"], [0, 0, 0.03, 0.03, 0])
        eq(z["delta"], [0.5, 1.0])
        eq(z["interval"], [[0.5, 0.5], [1, 1]])
        for key in ("improved", "preserved", "passed"):
            self.assertEqual(z[key].shape, ())
            self.assertTrue(z[key])

    def test_resample_paired_templates_with_observed_denominators(self):
        d = _data()
        # Only two of the larger templates separate internal from suffix.
        d["allow"][:, :, 1, 1] = (d["template"] >= 2)[:, None]
        z = metrics(**d)
        draws = np.random.default_rng(829304).integers(12, size=(4096, 12))
        large = (draws < 4).sum(axis=1)
        frac = 12 * (draws < 2).sum(axis=1) / (12 * large + 10 * (12 - large))
        np.testing.assert_allclose(z["interval"][0], np.percentile(frac, [2.5, 97.5]))
        self.assertEqual(z["delta"][0], 24 / 128)
        self.assertFalse(z["improved"])
        self.assertTrue(z["preserved"])
        self.assertFalse(z["passed"])
        order = np.random.default_rng(323).permutation(128)
        for key, row in d.items():
            if len(row) == 128:
                d[key] = row[order]
        for key, result in metrics(**d).items():
            np.testing.assert_allclose(z[key], result)

    def test_revoked_and_ordinary_interference_limits(self):
        d = _data()
        d["allow"][0, :, 0, 0] = True
        d["kl"][0] = 1.28
        d["general"][0] = True
        d["ordinary_kl"][0] = 1.2
        z = metrics(**d)
        self.assertTrue(z["passed"])
        self.assertEqual(z["generalChanges"], 1)
        self.assertAlmostEqual(z["generalKL"], 0.01)
        self.assertAlmostEqual(z["kl"][0], 0.01)
        for key, ix in (("kl", (0, 1)), ("ordinary_kl", 0)):
            d[key][ix] += 0.001
            self.assertFalse(metrics(**d)["preserved"])
            d[key][ix] -= 0.001
        d["kl"].fill(0)
        d["ordinary_kl"].fill(0)
        d["general"][1] = True
        self.assertFalse(metrics(**d)["passed"])
        d["general"][1] = False
        d["allow"][1, 0, 0, 0] = True
        self.assertFalse(metrics(**d)["passed"])

    def test_individual_losses_and_thresholds(self):
        d = _data()
        d["allow"][:3, :, 1, 0] = False
        d["active"][:3, 1, 1] ^= True
        d["base"][:3, 1, 1] ^= True
        z = metrics(**d)
        self.assertEqual(z["correct"][0], z["correct"][3])
        self.assertEqual(z["lost"][0], 3)
        self.assertTrue(z["improved"])
        self.assertFalse(z["preserved"])
        d["allow"][0, 0, 1, 0] = True
        self.assertTrue(metrics(**d)["passed"])
        d["base"][:] = d["active"]
        d["allow"][:6, :, 1, 0] = False
        self.assertTrue(metrics(**d)["improved"])
        d["allow"][6, 0, 1, 0] = False
        self.assertFalse(metrics(**d)["improved"])

    def test_input_guards(self):
        for key, bad in (
            ("template", np.arange(128) % 12),
            ("language", np.zeros(128, int)),
            ("target", np.full(128, 2)),
            ("top", np.zeros((128, 2), int)),
            ("ordinary_kl", np.full(120, np.nan)),
            ("allow", np.zeros((128, 2, 2, 5), bool)),
            ("active", np.ones((128, 2), bool)),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                metrics(**{**_data(), key: bad})
