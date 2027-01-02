"""Synthetic feedback replay using a separate, factorized one-stream oracle."""

import unittest

import numpy as np
from rtm_repair_memolinkfeedback_replay import replay
from test_repair_memolinknoise_replay import _NEW, _OLD, _decide


def fixture():
    # The exact source and rule in this synthetic example are both zero.
    # The scalar reference's final reply is therefore zero for any query.
    t = np.arange(256)
    count = (t * 5) % 9
    prob = np.tile([0.25] * 4, (256, 1))
    prob[t % 3 == 1] = [0.55, 0.45, 0, 0]
    prob[t % 3 == 2] = [0.55, 0, 0.45, 0]
    calibration = np.zeros((256, 4, 2), dtype=int)
    calibration[t % 2 == 1, 0, 0] = 1
    h = {
        "risk": np.empty((256, 6, 2)),
        "loss": np.empty((256, 6)),
        "posterior": np.empty((256, 6, 8)),
        "current": np.empty((256, 6), dtype=int),
        "future": np.empty((256, 6, 3), dtype=int),
        "probe": np.tile([2, 3, 4], (256, 6, 1)),
        "answer": np.zeros((256, 6, 3), dtype=int),
    }
    h["answer"][:, :, 0] = (1 - t // 2 % 2)[:, None]
    h["answer"][:, :, 1] = (1 - t % 2)[:, None]
    levels = np.array([0.25, 0.5, 0.75])
    shifts = np.array([0.0, 0.5, 1.0])
    weights = np.ones((6, 3, 3)) / 9
    weights[2:5] = np.eye(3)[:, None] / 3
    weights[5] = np.array([[0], [1], [0]]) / 3
    for i in t:
        h["risk"][i, :, 0] = weights.sum(2) @ levels
        h["risk"][i, :, 1] = weights.sum(1) @ shifts
        stable = (1 + 6 / (1 + 7.0 ** (8 - 2 * count[i]))) / 8
        novelty = 0.5 + (stable - 0.5) * (1 - 2 * levels)
        prior = (1 - novelty[:, None]) * _OLD + novelty[:, None] * _NEW
        shared = 256 / 337 if i % 2 == 0 else 0
        common = np.array([shared, 0.5, 1 - shared])[:, None]
        error = (
            common * np.array([0.75, 0, 0, 0.25])
            + (1 - common) * np.array([9, 3, 3, 1]) / 16
        )
        d = 3 - i % 4
        likelihood = np.repeat(error[:, np.arange(4) ^ d], 2, axis=1)
        joint = weights[..., None] * prior[None, :, None] * likelihood[None, None]
        h["loss"][i] = -np.log(joint.sum(axis=(1, 2, 3)))
        for method in range(6):
            rule = joint[method].sum(axis=(0, 1))
            query, _, after, now, future = _decide(prob[i], rule / rule.sum(), True)
            h["probe"][i, method, 2] = query
            h["posterior"][i, method] = after
            h["current"][i, method] = now
            h["future"][i, method] = future
            # A source query contributes the same factor to all nine
            # risk states. Rule queries mask the incompatible rule codes.
            if method != 1 and query >= 4:
                bit = {4: 1, 5: 4, 6: 2}[query]
                joint[method] *= (np.arange(8) & bit) == 0
        weights = joint.sum(-1)
        weights /= weights.sum(axis=(1, 2), keepdims=True)
        weights[:5] += (weights[:5].mean(1, keepdims=True) - weights[:5]) / 64
        active = [0, 1, 5]
        weights[active] += (
            weights[active].mean(2, keepdims=True) - weights[active]
        ) / 64

    def streams(x):
        return np.concatenate([x] * 32)

    return (
        streams(prob),
        streams(count),
        streams(calibration),
        {k: streams(a) for k, a in h.items()},
    )


class FeedbackReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.args = fixture()

    def test_all_choices_and_both_updates(self):
        current, future = replay(*self.args)
        h = self.args[-1]
        np.testing.assert_array_equal(current, h["current"])
        np.testing.assert_array_equal(future, h["future"])
        np.testing.assert_array_equal(np.unique(h["probe"][..., 2]), [0, 1, 4, 5, 6])
        np.testing.assert_allclose(h["risk"][::256, :2], 0.5)
        np.testing.assert_allclose(h["risk"][:, 5, 0], 0.5)
        np.testing.assert_allclose(
            h["risk"][:, 2:5, 1], np.tile([0, 0.5, 1], (8192, 1))
        )
        np.testing.assert_allclose(h["posterior"][0, 0], h["posterior"][0, 1])
        self.assertFalse(np.allclose(h["risk"][1, 0], h["risk"][1, 1]))

    def test_reject_late_forecast_and_corrupt_predictions(self):
        prob, count, cal, h = self.args
        for name in ("risk", "loss", "posterior", "current", "future"):
            bad = h[name].copy()
            if name == "risk":
                bad[0, 0] = h["risk"][1, 0]
            elif name == "loss":
                bad[0, 0] += 0.015
            elif name == "posterior":
                bad[0, 0] = 1 / 8
            else:
                bad.flat[0] ^= 1
            with self.subTest(name=name), self.assertRaisesRegex(AssertionError, name):
                replay(prob, count, cal, {**h, name: bad})

    def test_reject_different_evidence_or_schedule(self):
        prob, count, cal, h = self.args
        bad = h["answer"].copy()
        bad[0, 1, 2] ^= 1
        with self.assertRaisesRegex(ValueError, "exact"):
            replay(prob, count, cal, {**h, "answer": bad})
        bad[0, 0, 0] ^= 1
        with self.assertRaisesRegex(ValueError, "singleton"):
            replay(prob, count, cal, {**h, "answer": bad})
        wrong = h["probe"].copy()
        wrong[1, 4, 2] = 3
        with self.assertRaisesRegex(AssertionError, "probe"):
            replay(prob, count, cal, {**h, "probe": wrong})
        with self.assertRaisesRegex(ValueError, "calibration"):
            replay(prob, count, cal[:, :3], h)
