"""Synthetic audit of historical reader fitting and slot-specific probabilities."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaythin_policy as lock


def fixture():
    rng = np.random.default_rng(72)
    cases = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    obs = {"trainTruth": np.stack([rng.permutation(cases) for _ in range(64)])}
    ep = {
        "choice": rng.integers(2, size=64),
        "weight": rng.uniform(0.55, 0.96, size=64),
    }
    return obs, ep


def capture(obs, ep, width):
    rng = np.random.default_rng(44 + width)
    h = rng.normal(size=(64, 4, 2, width)).astype(np.float32)
    h[1::2] += 3.0
    h[..., -1] = -2.0
    x = h.reshape(32, 2, 4, 2, width).swapaxes(0, 1).reshape(2, 256, width)
    x = x.astype(np.float64)
    mean = x.mean(axis=1)
    scale = x.std(axis=1)
    scale[scale == 0] = 1
    coef = []
    for lang, features in enumerate(x):
        z = (features - mean[lang]) / scale[lang]
        y = 2 * obs["trainTruth"][lang::2].reshape(256) - 1
        coef.append(np.linalg.solve(z.T @ z + 0.1 * width * np.eye(width), z.T @ y))
    binding = rng.normal(size=(32, 4, width)).astype(np.float32)
    timed = np.empty((7, 64, 4))
    intervention = np.empty((4, 64, 4))
    for i, (bit, w) in enumerate(zip(ep["choice"], ep["weight"])):
        p = w if bit else 1 - w
        slot, pair = divmod(i, 32)
        a, b = binding[pair, :2]
        binding[pair, 2 + slot] = (1 - p) * a + p * b
        timed[:, i] = np.array([bit, bit, p, p, bit, 0.5, p])[:, None]
        intervention[:, i] = np.array([p, 1 - p, p, p])[:, None]
    scores = rng.normal(size=timed.shape)
    scores[:, :, 0] = 0
    alternate = rng.normal(size=intervention.shape)
    alternate[:, :, 1] = 0
    return {
        "trainHidden": h,
        "mean": mean,
        "scale": scale,
        "coef": np.stack(coef),
        "binding": binding,
        "timedP": timed,
        "interventionP": intervention,
        "timedScore": scores,
        "timedPred": (scores > 0).astype(np.int64),
        "interventionScore": alternate,
    }


class ThinPolicyTest(unittest.TestCase):
    def test_lock_without_new_labels_including_exact_ties(self):
        obs, ep = fixture()
        records = {
            8913: obs,
            8914: ep,
            8915: capture(obs, ep, 7),
            8916: capture(obs, ep, 13),
        }
        pins = {n: str(n) for n in records}
        with (
            patch.object(lock.data, "PINS", pins),
            patch.object(lock.data, "read", side_effect=records.__getitem__),
            patch.object(
                lock.data, "labels", side_effect=AssertionError("Outcome leak")
            ),
        ):
            meta, out = lock.report()
        self.assertEqual(meta["run"], 8917)
        self.assertEqual(meta["sources"], list(pins.values()))
        self.assertEqual(set(out), {"pred", "intervention"})
        for key, name, arms in (
            ("pred", "timedScore", 7),
            ("intervention", "interventionScore", 4),
        ):
            self.assertEqual(out[key].shape, (2, arms, 64, 4))
            self.assertEqual(out[key].dtype, np.int64)
            for model in range(2):
                np.testing.assert_array_equal(
                    out[key][model], records[8915 + model][name] > 0
                )

    def test_training_audit_detects_wrong_fit_and_label_order(self):
        obs, ep = fixture()
        for key in ("mean", "scale", "coef", "trainHidden"):
            row = capture(obs, ep, 9)
            row[key].flat[-1] += 0.2
            with self.subTest(key=key), self.assertRaises(ValueError):
                lock.policy(obs, ep, row)
        row = capture(obs, ep, 8)
        obs["trainTruth"] = obs["trainTruth"][..., ::-1]
        with self.assertRaisesRegex(ValueError, "ridge"):
            lock.policy(obs, ep, row)

    def test_wrong_slot_or_wrong_probability(self):
        obs, ep = fixture()
        row = capture(obs, ep, 12)
        row["binding"][:, 2:] = row["binding"][:, [3, 2]]
        with self.assertRaisesRegex(ValueError, "binding"):
            lock.policy(obs, ep, row)
        for key in ("timedP", "interventionP"):
            row = capture(obs, ep, 8)
            for arm in range(len(row[key])):
                with self.subTest(key=key, arm=arm):
                    value = row[key][arm, 42, 2]
                    row[key][arm, 42, 2] = value + 1e-6
                    lock.policy(obs, ep, row)
                    row[key][arm, 42, 2] = value + 6e-6
                    with self.assertRaisesRegex(ValueError, key):
                        lock.policy(obs, ep, row)
                    row[key][arm, 42, 2] = value

    def test_invalid_captures_fail_before_locking(self):
        obs, ep = fixture()
        row = capture(obs, ep, 9)
        row["timedPred"][0, 0, 0] = 1
        with self.assertRaisesRegex(ValueError, "decision"):
            lock.policy(obs, ep, row)
        row = capture(obs, ep, 9)
        row["binding"][0] = 1
        with self.assertRaisesRegex(ValueError, "Indistinguishable"):
            lock.policy(obs, ep, row)
        for key in capture(obs, ep, 9):
            row = capture(obs, ep, 9)
            row[key] = row[key][:-1]
            with self.subTest(key=key), self.assertRaises(ValueError):
                lock.policy(obs, ep, row)
        row = capture(obs, ep, 9)
        row["interventionScore"][2, 1, 3] = np.nan
        with self.assertRaises(ValueError):
            lock.policy(obs, ep, row)
