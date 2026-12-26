"""Small synthetic state and feature catalogs for the R5775/76 verifier."""

import json
import unittest

import numpy as np
import rtm_rounding_backbone_verify as audit

NTRAIN = 16
NTEST = 8
N = NTRAIN + 3 * NTEST
NORMAL = slice(NTRAIN, NTRAIN + NTEST)
BAD = slice(NTRAIN + NTEST, NTRAIN + 2 * NTEST)
RESTORED = slice(NTRAIN + 2 * NTEST, N)


def fixture(*, normalization=NTRAIN):
    rng = np.random.default_rng(681)
    states = rng.normal(size=(3, N, 16))
    logits = rng.normal(size=(3, N, 3))
    features = rng.normal(size=(3, N, 5, 16))
    for x in (states, logits, features):
        x[:, RESTORED] = x[:, NORMAL]
    features[:, :, 1, 9] = 0
    features[:, BAD, 0, 3] += 4
    inputs = {
        "states": states,
        "logits": logits,
        "y": rng.integers(2, size=NTRAIN).astype(float),
        "costs": np.array([[0.2, 0.1, 0.0], [0.0, 0.05, 0.25]]),
        "note": "unrelated metadata",
    }
    rms = np.array([0.03, 0.15, 0.4, 0.078])
    h, r = np.split(states, 2, axis=-1)
    z = np.tanh(np.stack((h, r), axis=-1)) * 0.15
    features[:, :, 3] = z.reshape(3, N, 16) / rms[-1]
    cross = np.prod(z, axis=-1)
    features[:, :, 4] = np.concatenate((cross, cross * cross), axis=-1)
    extra = np.zeros((3, N, 1, 16))
    extra[:, :, 0, 0] = logits[:, :, 0]
    bank = np.concatenate((features, extra), axis=2)
    center = bank[:, :normalization].mean(1)
    deviation = bank - center[:, None]
    scale = np.linalg.norm(deviation[:, :normalization], axis=1) / np.sqrt(
        normalization
    )
    scale[scale < 1e-12] = 1e-12
    coef = rng.normal(scale=0.15, size=(3, 6, 17))
    corrected = np.empty((3, N, 6))
    for seed, arm in np.ndindex(3, 6):
        x = deviation[seed, :, arm] / scale[seed, arm]
        design = np.column_stack((np.ones(N), x))
        corrected[seed, :, arm] = logits[seed, :, 0] + design @ coef[seed, arm]
    p = 1 / (1 + np.exp(-corrected))
    risks = np.stack((p, 1 - p), axis=-1) @ inputs["costs"]
    return inputs, {
        "features": features,
        "rms": rms,
        "coef": coef,
        "probabilities": p,
        "choices": np.argmin(risks, axis=-1),
        "trainCenter": center,
        "trainScale": scale,
        "calibratedLogits": corrected,
    }


def verify(inputs, results):
    return audit.verify(inputs, results, ntrain=NTRAIN, ntest=NTEST)


def minimal(results):
    return {
        k: results[k] for k in ("features", "rms", "coef", "probabilities", "choices")
    }


class TestBackboneVerify(unittest.TestCase):
    def test_full_replay_and_minimal_arrays(self):
        inputs, results = fixture()
        for value in (*inputs.values(), *results.values()):
            if isinstance(value, np.ndarray):
                value.flags.writeable = False
        for r in (results, minimal(results)):
            summary = verify(inputs, r)
            json.dumps(summary, allow_nan=False)
            self.assertLess(summary["maximum"], 1e-12)
            self.assertEqual(summary["checkedChoices"], 3 * N * 6)
            self.assertEqual(summary["restoredMax"], 0)
            self.assertGreater(
                min(row[0] for row in summary["changedProbabilities"]), 0
            )

    def test_no_holdout_or_wrong_channel_normalization(self):
        inputs, results = fixture(normalization=N)
        with self.assertRaisesRegex(ValueError, "probability"):
            verify(inputs, minimal(results))
        for arm, name in ((3, "write"), (4, "product")):
            inputs, results = fixture()
            results["features"][1, 0, arm, 15] += 1e-5
            with self.subTest(arm=arm), self.assertRaisesRegex(ValueError, name):
                verify(inputs, results)

    def test_each_arm_and_policy_are_independently_checked(self):
        inputs, results = fixture()
        for arm in range(6):
            altered = results["probabilities"].copy()
            altered[2, 0, arm] += 1e-4
            with (
                self.subTest(arm=arm),
                self.assertRaisesRegex(ValueError, "probability"),
            ):
                verify(inputs, {**results, "probabilities": altered})
        inputs["costs"][:] = 0.5
        results["choices"][:] = 0
        verify(inputs, results)
        results["choices"][0, -1, 5] = 1
        with self.assertRaisesRegex(ValueError, "choice"):
            verify(inputs, results)

    def test_restore_and_damage(self):
        inputs, results = fixture()
        inputs["logits"][2, -1, 1] += 1
        with self.assertRaisesRegex(ValueError, "restored logits"):
            verify(inputs, results)
        inputs, results = fixture()
        for key in (
            "states",
            "logits",
            "features",
            "probabilities",
            "choices",
            "calibratedLogits",
        ):
            a = inputs[key] if key in inputs else results[key]
            a[1, BAD] = a[1, NORMAL]
        with self.assertRaisesRegex(ValueError, "Damage"):
            verify(inputs, results)

    def test_invalid_inputs_and_optional_archive_checks(self):
        inputs, results = fixture()
        for key in ("trainCenter", "trainScale", "calibratedLogits"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                verify(inputs, {**results, key: results[key] + 0.1})
        for overrides in (
            {"states": inputs["states"].astype(np.float32)},
            {"logits": inputs["logits"][:, :-1]},
            {"y": np.full(NTRAIN, 0.5)},
            {"costs": np.full((2, 3), np.nan)},
        ):
            with self.assertRaises(ValueError):
                verify({**inputs, **overrides}, results)
        with self.assertRaises(ValueError):
            verify(inputs, {**results, "rms": np.zeros(4)})
