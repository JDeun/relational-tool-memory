"""Synthetic checks for the conditional readout verifier. No experiment imports."""

import json
import unittest

import numpy as np
import rtm_regex_backbone_verify as audit

TRAIN = 16
TEST = 8
N = TRAIN + 3 * TEST
CLEAN = slice(TRAIN, TRAIN + TEST)
BAD = slice(TRAIN + TEST, TRAIN + 2 * TEST)
RESTORED = slice(TRAIN + 2 * TEST, N)


def _fixture(stationary=False):
    rng = np.random.default_rng(412)
    y = np.tile(np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.uint8), (4, 1))
    states = rng.uniform(-1, 1, (3, N, 16))
    base = rng.uniform(0.03, 0.97, (3, N, 3))
    features = rng.normal(size=(3, N, 5, 16))
    features[:, :, 0] += 0.5
    rms = np.array([0.1, 0.2, 0.3, 0.4])
    coef = rng.normal(scale=0.2, size=(3, 3, 6, 17))
    if stationary:
        # Balanced label quadruples have identical nuisance features. Conditional
        # arms with slope 1 have residual ±0.001, cancelling the ridge term.
        for a in (features, states):
            a[:, :TRAIN] = np.repeat(a[:, :4], 4, axis=1)
        sign = 2.0 * y[:, 1] - 1
        features[:, :TRAIN, 0, 0] = 2 * sign + 1
        base[:, :TRAIN, 0] = 0.5
        offset = (np.log(999) - 1) * sign + 0.25
        base[:, :TRAIN, 1:] = 1 / (1 + np.exp(-offset[:, None]))
        coef.fill(0)
        coef[:, 1:, :, 0] = -0.25
        coef[:, 1:, 0, 1] = 1
        coef[:, 1:, 5, 1] = 1
    for a in (states, base, features):
        a[:, RESTORED] = a[:, CLEAN]
    h, r = np.split(states, 2, axis=-1)
    z = 0.15 * np.tanh(np.stack((h, r), -1))
    features[:, :, 3] = z.reshape(3, N, 16) / rms[-1]
    cross = z.prod(axis=-1)
    features[:, :, 4] = np.concatenate((cross, cross**2), axis=-1)
    center = np.zeros((3, 3, 6, 16))
    scale = np.empty_like(center)
    p = np.empty((3, N, 7, 3))
    for s, cond in np.ndindex(3, 3):
        x = np.zeros((N, 7, 16))
        x[:, :5] = features[s]
        b = base[s, :, cond]
        offset = np.log(b / (1 - b))
        x[:, 5, 0] = offset
        fit = x[:TRAIN, :6]
        if cond:
            fit = fit[y[:, 0] == cond - 1]
        center[s, cond] = fit.mean(0)
        scale[s, cond] = np.maximum(fit.std(0), 1e-12)
        for arm in range(7):
            head = arm if arm < 6 else 0
            design = (x[:, arm] - center[s, cond, head]) / scale[s, cond, head]
            score = np.column_stack((np.ones(N), design)) @ coef[s, cond, head]
            p[s, :, arm, cond] = 1 / (1 + np.exp(-offset - score))
    return {"labels": y, "states": states, "base": base}, {
        "rms": rms,
        "features": features,
        "coef": coef,
        "trainCenter": center,
        "trainScale": scale,
        "probabilities": p,
    }


def _verify(inputs, results):
    return audit.verify(inputs, results, ntrain=TRAIN, ntest=TEST)


class TestConditionalReplay(unittest.TestCase):
    def test_reconstruction_and_diagnostic_gradient(self):
        inputs, results = _fixture()
        for a in (*inputs.values(), *results.values()):
            a.flags.writeable = False
        doc = _verify(inputs, results)
        json.dumps(doc, allow_nan=False)
        self.assertEqual(doc["trainingRows"], [16, 8, 8])
        self.assertLess(doc["maximum"], 1e-12)
        self.assertGreater(doc["gradientMax"], 0.001)
        self.assertEqual(np.shape(doc["gradientByFit"]), (3, 3, 6))
        self.assertEqual(doc["changedProbabilities"], [8, 8, 8])

    def test_nonzero_penalized_optimum_and_unpenalized_intercepts(self):
        inputs, results = _fixture(stationary=True)
        self.assertLess(_verify(inputs, results)["gradientMax"], 1e-12)
        inputs["labels"][:, 1] ^= 1
        self.assertGreater(_verify(inputs, results)["gradientMax"], 0.9)

    def test_every_condition_and_arm(self):
        inputs, results = _fixture()
        for arm, cond in np.ndindex(7, 3):
            p = results["probabilities"].copy()
            p[1, 0, arm, cond] *= 0.5
            with (
                self.subTest(arm=arm, cond=cond),
                self.assertRaisesRegex(ValueError, "probability"),
            ):
                _verify(inputs, {**results, "probabilities": p})

    def test_subset_normalization_and_raw_controls(self):
        for key in ("trainCenter", "trainScale"):
            inputs, results = _fixture()
            results[key][:, 1] = results[key][:, 0]
            with self.assertRaisesRegex(ValueError, "training"):
                _verify(inputs, results)
        for arm, name in ((3, "write"), (4, "product")):
            inputs, results = _fixture()
            results["features"][1, 2, arm, 5] += 1e-4
            with self.assertRaisesRegex(ValueError, name):
                _verify(inputs, results)

    def test_damage_and_restoration(self):
        for block, message in ((BAD, "damaged"), (RESTORED, "restored")):
            inputs, results = _fixture()
            for name in ("states", "base", "features", "probabilities"):
                a = inputs[name] if name in inputs else results[name]
                a[2, block] = a[2, CLEAN] if block == BAD else a[2, BAD]
            with self.assertRaisesRegex(ValueError, message):
                _verify(inputs, results)

    def test_bad_training_labels_or_base(self):
        inputs, results = _fixture()
        inputs["base"][0, 1, 2] = 0
        with self.assertRaises(ValueError):
            _verify(inputs, results)
        inputs, results = _fixture()
        inputs["labels"][:, 0] = 1
        with self.assertRaisesRegex(ValueError, "Empty"):
            _verify(inputs, results)
