"""Single-state decoding tests with generated features and no study data."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayonestate_policy as policy

eq = np.testing.assert_array_equal


def _pairs(n):
    a = np.arange(64 * n).reshape(64, n) % 8
    return np.stack((a, (a + 3) % 8), axis=-1)


def _raw(train, future, width):
    def states(rows):
        a, b = np.eye(8, width, dtype=np.float32)[rows].transpose(2, 0, 1, 3)
        empty = np.ones_like(a)
        return [empty, a + 2, b + 2, 7 - a, 7 - b]

    held = states(future)
    scores = np.eye(8)[future[..., [0, 0, 1, 1, 0, 1, 0]]].transpose(0, 2, 1, 3)
    scores[:, 0] = 0
    return {
        "trainHidden": np.stack(states(train), axis=1),
        "hidden": np.stack([*held, held[2], held[1]], axis=1),
        "scores": scores,
    }


class OneStateTest(unittest.TestCase):
    def setUp(self):
        self.train, self.future = _pairs(16), _pairs(4)
        self.allowed = np.sort(self.future, axis=-1)
        self.raw = _raw(self.train, self.future, 8)

    def test_matches_augmented_least_squares(self):
        rng = np.random.default_rng(911)
        h = rng.normal(size=(64, 5, 16, 6)).astype(np.float32)
        means, weights = policy.fit(h, self.train)
        eq(weights[0], 0)
        eq(means.dtype, np.float64)
        eq(weights.dtype, np.float64)
        target = np.eye(8)[self.train[..., 0]] - np.eye(8)[self.train[..., 1]]
        y = np.concatenate((target.reshape(-1, 8), -target.reshape(-1, 8)))
        for i, (a, b) in enumerate(((0, 0), (1, 2), (3, 4))):
            x = np.concatenate((h[:, a], h[:, b])).astype(float).reshape(-1, 6)
            np.testing.assert_allclose(means[i], x.mean(0))
            x -= x.mean(0)
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            coef = np.linalg.lstsq(
                np.vstack((x, 0.1 * np.eye(6))),
                np.vstack((y, np.zeros((6, 8)))),
                rcond=None,
            )[0]
            np.testing.assert_allclose(weights[i], coef, atol=1e-12)

    def test_head_assignment_and_two_cache_sign(self):
        pred, native, contrast, *_ = policy.freeze(self.raw, self.train, self.allowed)
        a, b = self.future.transpose(2, 0, 1)
        lower = self.allowed[..., 0]
        eq(pred, np.stack([lower, a, b, a, b, b, a], axis=1))
        eq(native, np.stack([lower, a, b, b, a, b, a], axis=1))
        eq(contrast[:, 0], np.stack([a, b], axis=1))
        eq(contrast[:, 1], np.stack([b, a], axis=1))

    def test_other_branch_cannot_affect_single_readout(self):
        original = policy.freeze(self.raw, self.train, self.allowed)
        self.raw["hidden"][:, 2] = self.raw["hidden"][:, 1]
        self.raw["scores"][:, 2] = self.raw["scores"][:, 1]
        changed = policy.freeze(self.raw, self.train, self.allowed)
        eq(original[0][:, 1], changed[0][:, 1])
        eq(changed[0][:, 1], changed[0][:, 2])
        eq(changed[2][:, 0, 0], self.allowed[..., 0])
        eq(changed[2][:, 0, 1], self.allowed[..., 0])

    def test_centered_zero_and_candidate_order(self):
        mean, weights = np.ones(8), np.eye(8)
        pair = np.array([3, 4])
        eq(policy.predict(mean, mean, weights, pair), 3)
        # The best overall score is not an offered digit.
        h = mean + np.array([10, 0, 0, 0, 2, 0, 0, 0])
        eq(policy.predict(h, mean, weights, pair), 4)
        with self.assertRaises(ValueError):
            policy.predict(h, mean, weights, pair[::-1])

    def test_report_separates_widths_and_needs_no_source_choice(self):
        panels = {
            8778: {"train": self.train, "future": self.future},
            8780: self.raw,
            8781: _raw(self.train, self.future, 11),
        }
        pins = {i: str(i) for i in range(8778, 8782)}
        with (
            patch.object(policy.data, "read", side_effect=panels.__getitem__),
            patch.object(policy.data, "PINS", pins),
        ):
            meta, out = policy.report()
        self.assertEqual(meta["sources"], list(pins.values()))
        for k in ("pred", "native", "contrast"):
            eq(out[k].dtype, np.int64)
            eq(out[k][0], out[k][1])
        self.assertEqual(out["pred"].shape, (2, 64, 7, 4))
        self.assertEqual(out["native"].shape, (2, 64, 7, 4))
        self.assertEqual(out["contrast"].shape, (2, 64, 2, 2, 4))
        for i, width in enumerate((8, 11)):
            self.assertEqual(out[f"means{i}"].shape, (3, width))
            self.assertEqual(out[f"weights{i}"].shape, (3, width, 8))
