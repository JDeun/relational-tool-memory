"""Verify receipt paths, exact prefix sharing, and independent comparison gates."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_surrogate_trial as trial
import torch

frozen = trial.seal.frozen
features = frozen.features


class ProspectiveChecks(unittest.TestCase):
    def test_sampling(self):
        weights = trial.scenarios()
        for w in weights.values():
            self.assertEqual(w.sum(), 1.0)
        paths = features.paths(256)
        self.assertEqual(paths.shape, (256, 17))
        self.assertFalse(paths[:, 0].any())
        bits = features.run.MASKS[paths[:, 9:]]
        np.testing.assert_array_equal(bits.sum(2), np.full((256, 8), 2))
        np.testing.assert_array_equal(bits.sum(1), np.full((256, 8), 2))
        np.testing.assert_array_equal(bits[0, -1], [1, 0, 0, 0, 0, 0, 0, 1])
        np.testing.assert_array_equal(weights["mixture"][9:], np.zeros(8))
        np.testing.assert_array_equal(weights["burst"][:9], np.zeros(9))

    def test_share_only_equal_prefix(self):
        doc = {"steps": np.arange(8)[None], "paths": np.array([[0, 2]])}
        x = torch.zeros((1, 2, 64, 2, 8))
        valid = torch.ones((1, 2, 64), dtype=torch.bool)
        x[0, 1, 1:, 0, 0] = 1
        idx, back = frozen.unique(doc, x, x, valid)
        self.assertEqual(len(idx), 127)
        self.assertEqual(back[0], back[64])
        self.assertNotEqual(back[1], back[65])
        bad = x.clone()
        bad[0, 1, 0, 0, 0] = 1
        with self.assertRaises(AssertionError):
            frozen.unique(doc, x, bad, valid)

    def test_restore_development_inputs(self):
        n = 2
        with np.load(features.run.PATH, allow_pickle=False) as f:
            end = f["offsets"][n]
            base = {k: f[k][:n] for k in ("steps", "original")}
            base.update(
                offsets=f["offsets"][: n + 1], predictions=f["predictions"][:, :end]
            )
        with np.load(features.data.data.tree.PATH, allow_pickle=False) as f:
            v = f["tree"][:, :end]
        flips = features.data.sample(384, 199602)[:n]
        doc = features.features(base, v, flips)
        with np.load(features.source.PATH, allow_pickle=False) as f:
            for k in ("slot", "state", "x", "keep"):
                np.testing.assert_allclose(
                    doc[k], f["test_" + k][:n], rtol=0, atol=2e-12
                )

    def test_partial_histories(self):
        w = trial.scenarios()["mixture"]
        a = np.zeros((2, 17, 64))
        a[0, 0, 3] = 1.0
        a[1, 4, 5] = -1.0
        data = trial.ratio(a, a != 0, w, np.array([[1, 1], [0, 2], [2, 0]]))
        self.assertEqual(data["weightedCount"], 0.5625)
        self.assertAlmostEqual(data["mean"], 7 / 9)
        self.assertEqual(data["valid"], 3)
        self.assertIsNone(
            trial.ratio(a, a != 0, trial.scenarios()["burst"], np.ones((1, 2)))["mean"]
        )

    def test_paired_comparison(self):
        draws = np.ones((8, 128))
        w = trial.scenarios()["mixture"]
        p = np.full((len(frozen.NAMES), 128, 17, 64), 0.5)
        p[frozen.NAMES.index("previous")] = 0.49
        p[frozen.NAMES.index("distilled")] = 0.490001
        y = np.zeros((128, 64))

        def check():
            risk = np.einsum("ahpt,p->aht", (p - y[:, None, :]) ** 2, w)
            return trial.compare(p, risk, w, draws)

        self.assertTrue(check()["equivalent"])
        p[frozen.NAMES.index("distilled")] = 0.491
        self.assertFalse(check()["equivalent"])
        p[frozen.NAMES.index("distilled")] = 0.49
        phase = np.broadcast_to(np.arange(64) % 5, (128, 64))
        added = np.ones_like(p[0], dtype=bool)
        matched = np.arange(128) % 2 == 0
        with patch.object(trial.old, "draws", return_value=draws):
            r = trial.grade(p, added, y, phase, matched, ~matched, 2)
        self.assertFalse(r["secondaryPass"])
        self.assertTrue(r["cases"]["mixture"]["substitution"]["equivalent"])
        self.assertAlmostEqual(
            r["cases"]["mixture"]["gain"]["previous"]["mean"], 0.49**2 - 0.25
        )
        self.assertEqual(r["cases"]["mixture"]["afterConfirmation"]["mean"], 0.0)
