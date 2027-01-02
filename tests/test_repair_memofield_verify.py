"""R7809. Synthetic primal-ridge oracle and display isolation tests."""

import unittest

import numpy as np
import rtm_repair_memofield_verify as v


def _primal(r):
    blocks = []
    for block in ("H", "Skip"):
        states = np.vstack((r["train" + block], r["test" + block])).astype(float)
        unit = states / np.linalg.norm(states, axis=1)[:, None]
        centered = unit - unit[:512].mean(axis=0)
        scale = np.sqrt(np.mean(np.linalg.norm(centered[:512], axis=1) ** 2))
        blocks.append(centered / scale)
    x, y = np.split(np.hstack(blocks) / np.sqrt(2), 2)
    # Solve the small feature-space system instead of a dual Gram system.
    return y @ np.linalg.solve(x.T @ x + np.eye(x.shape[1]) / 8, x.T)


def _inputs():
    rng = np.random.default_rng(7809)
    raw = []
    for width in (5, 8):
        r = {
            name: rng.normal(size=(512, width)).astype(np.float32)
            for name in ("trainH", "trainSkip", "testH", "testSkip")
        }
        for key in ("trainBase", "testBase"):
            r[key] = rng.normal(size=(512, 2)).astype(np.float32)
        r["replaced"] = rng.normal(size=(512, 4, 2)).astype(np.float32)
        r["kernel"] = _primal(r)
        raw.append(r)
    return raw


def _oracle(raw):
    expected = np.tile([1, -1, -1, 1], 128)
    margins = np.empty((2, 512, 10))
    for m, r in enumerate(raw):
        base = r["trainBase"].astype(float) @ np.array([1.0, -1.0])
        test = r["testBase"].astype(float) @ np.array([1.0, -1.0])
        edited = r["replaced"].astype(float) @ np.array([1.0, -1.0])
        bias = np.repeat(base.reshape(-1, 2).mean(1), 2)
        centered = base - bias
        languages = base.reshape(64, 2, 4).mean((0, 2))
        for j, (_, lang, q, rev) in enumerate(np.ndindex(64, 2, 2, 2)):
            w = r["kernel"][j]
            gt = test[j]
            margins[m, j] = [
                (gt - edited[j, 0]) / 2,
                gt,
                gt - languages[lang],
                w @ centered,
                w @ expected,
                gt - base.mean() - w @ (bias - base.mean()),
                (gt - edited[j, 1]) / 2,
                (gt - edited[j, 2]) / 2,
                (gt - edited[j, 3]) / 2,
                gt - test[j - rev : j - rev + 2].mean(),
            ]
    vote = np.where(abs(margins) > 1e-12, np.sign(margins), 0).astype(np.int8)
    score = (vote == expected[:, None]) + 0.5 * (vote == 0)
    z = {
        "margins": margins.reshape(2, 64, 2, 2, 2, 10),
        "vote": vote.reshape(2, 64, 2, 2, 2, 10),
    }
    y = {
        "groups": np.stack(
            [score[:, i : i + 32].mean(1) for i in range(0, 512, 32)], 1
        ),
        "overall": score.mean(1),
        "domain": np.stack([score[:, :256].mean(1), score[:, 256:].mean(1)], 1),
        "language": np.stack(
            [score[:, np.arange(512) % 8 // 4 == i].mean(1) for i in (0, 1)], 1
        ),
        "disagreement": (vote[:, ::2] != -vote[:, 1::2]).mean(1),
    }
    return z, y


class TestFieldVerify(unittest.TestCase):
    def test_primal_ridge_and_all_metrics(self):
        raw = _inputs()
        z, y = _oracle(raw)
        result = v.verify(raw, z, y)
        for k in y:
            np.testing.assert_array_equal(result[k], y[k])
        np.testing.assert_array_equal(result["disagreement"][:, 9], 0)

    def test_single_display_prediction_excludes_other_test_states(self):
        r = _inputs()[0]
        independent = v._fit(r)
        before = v._margins(r, independent)
        for key in ("testH", "testSkip", "testBase", "replaced"):
            r[key][1:] *= -3
        kernel = v._fit(r)
        after = v._margins(r, kernel)
        np.testing.assert_allclose(kernel[0], independent[0], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(before[0, 0, 0, 0, :9], after[0, 0, 0, 0, :9])
        self.assertNotEqual(before[0, 0, 0, 0, 9], after[0, 0, 0, 0, 9])

    def test_bilateral_ties_and_orientation(self):
        vote = np.zeros((2, 64, 2, 2, 2, 10), np.int8)
        vote[..., 0] = np.array([[1, -1], [-1, 1]])
        vote[..., 1] = 1
        vote[0, 0, 0, 0, 1, 2] = -1
        result = v.recount(vote)
        np.testing.assert_array_equal(
            result["overall"][0, :3], [1, 0.5, 0.5 + 1 / 1024]
        )
        np.testing.assert_array_equal(result["disagreement"][0, :4], [0, 1, 1 / 256, 0])

    def test_zero_row_and_degenerate_training_block(self):
        r = _inputs()[0]
        r["trainH"][5] = 0.0
        r["testH"][3] = 0.0
        self.assertTrue(np.isfinite(v._fit(r)).all())
        r["trainH"][:] = 0.0
        with self.assertRaises(ValueError):
            v._fit(r)

    def test_changed_weights_controls_and_scores_are_rejected(self):
        raw = _inputs()
        z, y = _oracle(raw)
        with self.assertRaises(AssertionError):
            v.verify(raw, z, dict(y, domain=y["domain"] + 0.01))
        with self.assertRaises(AssertionError):
            v.verify(raw, dict(z, vote=-z["vote"]), y)
        raw[1]["kernel"][1, 4] += 2e-6
        with self.assertRaises(AssertionError):
            v.verify(raw, z, y)
        raw[0]["replaced"][111, 1, 0] += 0.5
        with self.assertRaises(AssertionError):
            v.verify(raw, z, y)
        raw[0]["trainH"][0, 0] = np.nan
        with self.assertRaises(ValueError):
            v._fit(raw[0])
