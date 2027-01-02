"""R8129 synthetic paired timing, trust and counterfactual checks."""

import unittest

import numpy as np
from rtm_repair_memotimed_metrics import metrics


def fixture():
    t = np.arange(24)
    truth = np.broadcast_to((t // 2) % 4, (2, 128, 24)).copy()
    obs = (truth & (2 - t % 2) > 0).astype(int)
    flag = np.zeros_like(obs)
    paths = np.repeat(truth[..., None], 6, axis=3)
    # In the switched group the first two schedules win on complementary
    # providers. An error on the unobserved bit preserves any verified bit.
    wrong = truth ^ (1 + t % 2)
    paths[1, 64:, :, 1] = wrong[1, 64:]
    paths[1, :64, :, 2] = wrong[1, :64]
    paths[1, :, :, 3:] = wrong[1, ..., None]
    review = np.full_like(paths, -1)
    for j, times in enumerate(
        (
            (0, 7, 12, 23),
            (0, 7, 12, 19),
            (2, 9, 14, 21),
            (4, 11, 16, 23),
            (4, 11, 16, 23),
        )
    ):
        for i in times:
            review[:, :, i, j] = obs[:, :, i]
    shadow = np.full_like(truth, -1)
    for i in (0, 7, 12):
        shadow[:, :, i] = truth[:, :, i + 2]
    return truth, {
        "obs": obs,
        "flag": flag,
        "review": review,
        "paths": paths,
        "pre": paths.copy(),
        "shadow": shadow,
    }


class TimingMetrics(unittest.TestCase):
    def test_switch_only_gate_and_bootstrap_reselection(self):
        truth, h = fixture()
        z = metrics(truth, h)
        self.assertTrue(z["improved"])
        np.testing.assert_array_equal(z["byPair"][1, :16, 1], 96)
        np.testing.assert_array_equal(z["byPair"][1, 16:, 1], 0)
        np.testing.assert_array_equal(z["byService"][1, :, 2], 768)
        np.testing.assert_array_equal(z["delta"], [[0, 0], [1, 0.5]])
        np.testing.assert_array_equal(z["total"], [6144, 4608, 4608, 3072, 3072, 3072])
        np.testing.assert_array_equal(z["overall"], z["total"] / 6144)
        draw = np.random.default_rng(812802).integers(32, size=(4096, 32))
        left = (draw < 16).mean(axis=1)
        expected = np.percentile(np.minimum(left, 1 - left), [2.5, 97.5])
        np.testing.assert_array_equal(z["interval"][1, 1], expected)
        h["paths"][1, ..., 5] = truth[1]
        self.assertFalse(metrics(truth, h)["improved"])

    def test_observed_bit_trust_is_pre_review(self):
        truth, h = fixture()
        h["obs"][0, :, 0] ^= 1
        h["flag"][0, :, 0] = 1
        h["pre"][0, :64, 0, 0] ^= 2
        h["pre"][0, :, 2, 0] ^= 2
        z = metrics(truth, h)
        np.testing.assert_array_equal(z["trust"][0, 0, 0], [1280, 64, 64, 128])
        np.testing.assert_array_equal(z["errors"][0, 0], [[1408, 0], [128, 128]])
        # None gets both bits right zero times, yet always trusts a correct bit.
        self.assertEqual(z["counts"][1, 5], 0)
        np.testing.assert_array_equal(z["trust"][1, 1, 5], [1536, 0, 0, 0])

    def test_delayed_shadow_alignment_and_final_censoring(self):
        truth, h = fixture()
        h["pre"][1, :, 0, 0] ^= 1
        h["paths"][1, :, 7, 0] ^= 2
        h["shadow"][1, :, 12] ^= 1
        h["paths"][1, :, 9, 0] ^= 2
        z = metrics(truth, h)
        np.testing.assert_array_equal(
            z["effects"][1, 0], [[256, 128, 256, 128, 0], [256, 128, 256, 128, 0]]
        )
        np.testing.assert_array_equal(
            z["effects"][1, 1], [[256, 256, 128, 0, 128], [128, 128, 0, 0, 128]]
        )
        counts = z["effects"]
        np.testing.assert_array_equal(
            counts[..., 2] - counts[..., 1], counts[..., 3] - counts[..., 4]
        )

    def test_bad_shadow_or_receipt(self):
        truth, h = fixture()
        h["shadow"][1, 0, 23] = 0
        with self.assertRaisesRegex(ValueError, "shadow"):
            metrics(truth, h)
        h["shadow"][1, 0, 23] = -1
        h["review"][0, 0, 0, 0] ^= 1
        with self.assertRaisesRegex(ValueError, "review"):
            metrics(truth, h)
