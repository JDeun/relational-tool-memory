"""Synthetic probes for permission, intervention and preservation criteria."""

import unittest

import numpy as np
from rtm_repair_memorevoke_metrics import metrics


def _data():
    ix = np.arange(128)
    target = ix % 2
    active = np.tile(target[:, None], (1, 2)).astype(bool)
    allowed = np.zeros((128, 2, 2), bool)
    allowed[:, 1, 0] = True
    allowed[:, :, 1] = True
    return {
        "allowed": allowed,
        "ordinary": np.zeros((120, 2), bool),
        "base": ~active,
        "active": active,
        "top": np.tile([1, 2], (248, 1)),
        "kl": np.full(248, 0.05),
        "target": target,
        "family": ix // 8,
        "template": ix % 4,
        "equal": ix % 3 == 0,
    }


class RevokeTest(unittest.TestCase):
    def test_counts_and_pair_breakdown(self):
        data = _data()
        z = metrics(**data)
        expected = np.array([[128, 128, 128], [128, 0, 0], [128, 0, 0], [0, 128, 0]])
        eq = np.testing.assert_array_equal
        eq(z["counts"], expected)
        eq(z["byLanguage"], np.tile(expected // 2, (2, 1, 1)))
        eq(z["byTemplate"], np.tile(expected // 8, (2, 4, 1, 1)))
        eq(z["equalCounts"], (expected > 0) * 43)
        self.assertEqual(z["equalN"], 43)
        eq(z["changes"], [[0, 0], [128, 0], [128, 120], [0, 0]])
        np.testing.assert_allclose(z["kl"], [[0, 0], [0.05, 0], [0.05, 0.05], [0, 0]])
        eq(z["eligible"], [True, False, False, False])
        eq(z["interval"], 1)
        self.assertEqual(z["delta"], 1)
        self.assertTrue(z["pass"])

    def test_gains_do_not_cancel_individual_losses(self):
        data = _data()
        data["allowed"][:4, 1, 0] = False
        data["active"][2:4, 1] ^= True
        data["base"][2:4, 1] ^= True
        z = metrics(**data)
        self.assertEqual(z["correct"][0], z["correct"][2])
        self.assertEqual(z["retained"][0], 124)
        self.assertEqual(z["lost"][0], 2)
        self.assertEqual(z["gained"][0], 2)
        self.assertFalse(z["pass"])
        data["allowed"][0, 1, 0] = True
        self.assertTrue(metrics(**data)["pass"])

    def test_general_and_revoked_use_separate_denominators(self):
        data = _data()
        data["allowed"][0, 0, 0] = True
        data["ordinary"][0, 0] = True
        data["kl"][0] = 1.28
        data["kl"][128] = 1.20
        z = metrics(**data)
        self.assertTrue(z["pass"])
        np.testing.assert_array_equal(z["changes"][0], [1, 1])
        np.testing.assert_allclose(z["kl"][0], [0.01, 0.01])
        data["ordinary"][1, 0] = True
        data["kl"][1:] = 0
        self.assertFalse(metrics(**data)["pass"])
        data["ordinary"][1, 0] = False
        data["kl"][0] = 1.281
        z = metrics(**data)
        self.assertFalse(z["pass"])
        np.testing.assert_array_equal(z["preserved"][0], [False, True])
        data["kl"].fill(0.01)
        np.testing.assert_array_equal(metrics(**data)["kl"][2], [0.01, 0.01])

    def test_pairing_language_families_and_permutation(self):
        data = _data()
        ix = np.arange(128)
        # All gains in one bilingual family yield a zero lower bound.
        data["allowed"][:, 0, 1] = data["family"] % 8 == 0
        z = metrics(**data)
        self.assertEqual(z["delta"], 1 / 8)
        self.assertFalse(z["pass"])
        draws = np.random.default_rng(828704).integers(8, size=(4096, 8))
        expected = np.percentile((draws == 0).mean(1), [2.5, 97.5])
        np.testing.assert_array_equal(z["interval"], expected)
        perm = np.random.default_rng(777).permutation(ix)
        for key, a in data.items():
            if len(a) == 128:
                data[key] = a[perm]
            elif len(a) == 248:
                data[key] = np.concatenate((a[perm], a[128:]))
        moved = metrics(**data)
        for key, v in z.items():
            np.testing.assert_allclose(moved[key], v, atol=1e-15, rtol=0)

    def test_invalid_inputs(self):
        for key, bad in (
            ("family", np.arange(128) % 8),
            ("template", np.zeros(128, int)),
            ("top", np.full((248, 2), -1)),
            ("kl", np.full(248, np.inf)),
            ("base", np.zeros((128, 2), int)),
            ("target", np.full(128, 2)),
            ("equal", np.zeros(120, bool)),
            ("ordinary", np.zeros((120, 3), bool)),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                metrics(**{**_data(), key: bad})
