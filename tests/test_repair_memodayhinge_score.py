"""Synthetic checks of stale item counts and the predeclared radius criteria."""

import unittest

import numpy as np
import rtm_repair_memodayhinge_counts as audit
import rtm_repair_memodayhinge_score as score

eq = np.testing.assert_array_equal


def example():
    rng = np.random.default_rng(4532)
    scores = rng.integers(-1, 2, (2, 15, 3, 3, 16, 16)).astype(np.float32)
    routes = rng.integers(9, size=(2, 4, 3, 2, 2, 32), dtype=np.uint8)
    indices, prior = np.tile(routes, (1, 1, 1, 1, 2, 1))
    truth = rng.choice([-1, 1], (4, 2, 32))
    labels = rng.random((16, 16, 2)) > 0.5
    return scores, indices, prior, truth, labels


class HingeScores(unittest.TestCase):
    def test_events(self):
        scores, indices, prior, truth, labels = example()
        expected = np.zeros((2, 3, 15, 4, 16))
        totals = np.zeros((2, 3, 15, 2))
        for h, r, t, site in np.ndindex(4, 3, 2, 32):
            ctx = site % 16
            side = int(truth[h, t, site] < 0)
            target = labels[ctx, :, side]
            stable = target == labels[ctx, :, 1 - side]
            for a in range(15):
                code = (prior if a == 11 else indices)[h, r, t, 1, site]
                b, s = divmod(int(code), 3)
                right = (scores[:, a, b, s, ctx] > 0) == target
                expected[:, r, a, h, ctx] += right.sum(-1) / 2
                for k, keep in enumerate((stable, ~stable)):
                    totals[:, r, a, k] += right[:, keep].sum(-1) / 8
        args = scores, indices, prior, truth, labels
        result = score.evaluate(*args)
        self.assertTrue(result["restored"])
        eq(result["context"], expected, strict=True)
        eq(audit.contexts(*args), expected, strict=True)
        eq(result["groups"], totals)
        eq(result["mean"], totals.sum(-1))
        eq(result["gain"], result["mean"][..., :1] - result["mean"])
        self.assertEqual(result["ci"].shape, (2, 3, 15, 2))

    def test_past_only_and_zero_margin(self):
        args = example()
        scores, indices, prior, _, labels = args
        labels.fill(True)
        indices.fill(0)
        prior.fill(8)
        scores.fill(0)
        scores[:, :, 2, 2] = 1
        expected = np.zeros((2, 3, 15, 4, 16))
        expected[:, :, 11] = 32
        values, groups = score.contexts(*args)
        eq(values, expected)
        eq(audit.contexts(*args), expected)
        eq(groups[..., 1], 0)
        eq(groups[:, :, 11, 0], 512)

    def test_invalid(self):
        for j, value in enumerate((np.nan, 9, 9, 0, 2)):
            args = list(example())
            if j == 4:
                args[j] = args[j].astype(int)
            args[j].flat[0] = value
            for func in (score.contexts, audit.contexts):
                with self.subTest(field=j, func=func), self.assertRaises(ValueError):
                    func(*args)

    def test_restoration(self):
        for key in (1, 2):
            for phase in (2, 3):
                args = example()
                x = args[key]
                x[..., phase, :] = (x[..., phase, :] + 1) % 9
                with self.assertRaises(ValueError):
                    score.contexts(*args)
                with self.assertRaises(AssertionError):
                    audit.contexts(*args)

    def test_thresholds(self):
        gain = np.full((2, 3, 15), -1.0)
        gain[:, 1, 1] = 1
        gain[:, 0, 2:8] = 8
        ci = np.stack((gain - 0.5, gain + 0.5), axis=-1)
        for value in score.masks(gain, ci).values():
            eq(value, [True, True])
        ci[0, 1, 1, 0] = 0
        gain[1, 2, 1] -= 0.01
        result = score.masks(gain, ci)
        eq(result["retained"], [True, False])
        eq(result["improved"], [False, False])
        eq(result["internal"], [True, True])
        for arm in range(2, 8):
            weak = gain.copy()
            weak[0, 0, arm] -= 0.01
            weak[1, 1, arm] -= 0.01
            eq(score.masks(weak, ci)["internal"], [False, False])
            bound = ci.copy()
            bound[0, 0, arm, 0] = 0
            eq(score.masks(gain, bound)["internal"], [False, True])
