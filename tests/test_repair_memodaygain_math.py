"""Independent kernel checks against the feature-space implementation."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaygain_math as audit
from rtm_repair_memodaygain_extra import direct_fit, normalized
from rtm_repair_memodaygain_policy import estimates
from rtm_repair_memodaygain_value import fit


def sample():
    rng = np.random.default_rng(8606)
    pairs = np.column_stack((np.arange(32) % 8, (np.arange(32) + 3) % 8))
    labels = np.where(np.arange(128) % 2, 1, -1)
    signs = -labels
    marked = np.repeat(rng.permutation(128), 2)
    target = np.repeat(pairs.T[(labels < 0).astype(int)], 2, axis=0)
    public = {"marked": marked}
    old = {"train": pairs, "trainY": pairs.T[(signs < 0).astype(int)], "test": pairs}
    frozen = {"signs": signs}
    for k in ("single", "dual"):
        frozen[k] = rng.standard_normal((2, 3, 11, 256))
    # Reader zero is always right on the first and second views, so both
    # targets are constant. Even tiny perturbations can change its priority.
    for k in ("single", "dual"):
        frozen[k][0, :, 0] = np.repeat(labels, 2)
    hist = {k: rng.standard_normal((384, 6)) for k in ("single_h", "single_final", "h")}
    hist["s0_linearF_v"] = rng.standard_normal(6)
    raw = {k: rng.standard_normal((384, 6)) for k in ("single_h", "single_final")}
    raw["s0_linearF_v"] = hist["s0_linearF_v"].copy()
    first = rng.standard_normal((3, 11, 256))
    first[:, :, ::7] = 0
    ids = np.arange(0, 256, 2)
    h, f = [hist[k][128 + ids] for k in ("single_h", "single_final")]
    # Construct feature-space coefficients without using the audit code.
    model = fit(
        h, f, frozen["single"][0][:, :, ids], frozen["dual"][0][:, :, ids], labels
    )
    del model["target"]
    model["direct"], model["intercept"] = direct_fit(h, f, model["center"], labels)
    train = hist["h"][:128]
    model["ridgeMean"] = train.mean(0)
    x = normalized(train - model["ridgeMean"])
    model["ridge"] = np.linalg.solve(x.T @ x + 0.01 * np.eye(6), x.T @ signs)
    ep = {"qwen_gain_" + k: v for k, v in model.items()}
    ep.update(
        calibrationRows=ids,
        train=pairs,
        trainY=old["trainY"],
        qwen_single_s0_linearF_v=hist["s0_linearF_v"].copy(),
    )
    records = {
        8584: public,
        8585: old,
        8586: hist,
        8588: frozen,
        8589: {"target": target},
    }
    return records, raw, ep, first


class KernelAudit(unittest.TestCase):
    def setUp(self):
        records, self.raw, self.ep, self.first = sample()
        self.history = records
        self.enterContext(
            patch.object(audit.previous, "read", side_effect=records.__getitem__)
        )

    def run_check(self):
        return audit.check(self.raw, self.ep, "qwen", self.first)

    def test_recover_coefficients_and_predictions_without_test_labels(self):
        results = self.run_check()
        self.assertTrue(results["within"])
        self.assertLess(results["fitError"], 1e-10)
        self.assertEqual(results["utility"].shape, (3, 11, 256, 2))
        self.assertEqual(results["direct"].shape, (256,))
        for k, v in zip(
            ("utility", "direct"),
            estimates(self.raw, self.first, self.ep, "qwen"),
            strict=True,
        ):
            np.testing.assert_allclose(results[k], v, atol=1e-10)
        assigned = audit._mask(results["utility"])
        self.assertTrue(assigned[:, 0, :, :, :2].all())
        self.assertFalse(assigned[:, 0, :, :, 2:].any())
        # Only the first arrival of each encoded policy participates in calibration.
        self.history[8588]["dual"][..., 1::2] *= -1
        np.testing.assert_array_equal(results["utility"], self.run_check()["utility"])

    def test_wrong_utility_and_direct_parameters(self):
        for key in (
            "center",
            "bias",
            "weight",
            "ridge",
            "ridgeMean",
            "direct",
            "intercept",
        ):
            array = self.ep["qwen_gain_" + key]
            saved = array.copy()
            array.flat[0] += 0.5
            with self.subTest(key=key):
                self.assertFalse(self.run_check()["within"])
            array[...] = saved

    def test_threshold_alone_does_not_protect_priority_ties(self):
        self.ep["qwen_gain_weight"][0, 0, 0, 0] = 1e-12
        results = self.run_check()
        self.assertLess(results["fitError"], 1e-9)
        self.assertFalse(results["within"])

    def test_wrong_indices_frozen_weights_and_conflicting_duplicates(self):
        for key in ("calibrationRows", "qwen_single_s0_linearF_v"):
            original = self.ep[key][0]
            self.ep[key][0] += 1
            with self.subTest(key=key), self.assertRaises(AssertionError):
                self.run_check()
            self.ep[key][0] = original
        target = self.history[8589]["target"]
        target[1] = target[2]
        with self.assertRaises(ValueError):
            self.run_check()

    def test_historical_labels_must_be_identifiable(self):
        labels = self.history[8589]["target"]
        labels[0, 0] = labels[2, 0]
        with self.assertRaises(ValueError):
            self.run_check()
        labels[0, 0] = labels[1, 0]
        self.history[8584]["marked"] = np.arange(256)
        with self.assertRaises(ValueError):
            self.run_check()
