"""Check the hindsight selector against every display pair on synthetic logits."""

import math
import unittest
from itertools import product

import numpy as np
import rtm_amplitude_bound as m


def fixture():
    rng = np.random.default_rng(5921)
    lo, hi = rng.normal(size=(2, 3, 224, 2))
    hi[1] = lo[1]
    perm = rng.permutation(224)
    truth = rng.integers(2, size=48, dtype=np.uint8)
    mask = rng.permutation(48) < 12
    return lo, hi, perm, truth, mask


def exhaustive(lo, hi, perm, truth, mask, scale):
    candidates = (lo[1], lo[0], hi[0], lo[2], hi[2])
    loss = np.empty((3, 48))
    hits = np.empty_like(loss)
    for j, label in enumerate(truth):
        a = np.flatnonzero(perm == 128 + 2 * j).item()
        b = np.flatnonzero(perm == 129 + 2 * j).item()
        for arm, n in enumerate((1, 3, 5)):
            best, correct = math.inf, 0.0
            for i, k in product(range(n), repeat=2):
                u, v = candidates[i][a], candidates[k][b]
                margin = ((u[0] - u[1]) + (v[1] - v[0])) / 2
                p = 1 / (1 + math.exp(-scale * margin))
                # Explicitly integrate the two true branches, including the
                # possibility that a purchased check reverses the code.
                cost = 0.04 * mask[j]
                for flip, weight in ((0, 0.75), (1, 0.25)):
                    if mask[j]:
                        estimate = 1 - p if flip else p
                    else:
                        estimate = 0.75 * p + 0.25 * (1 - p)
                    cost += weight * (estimate - (int(label) ^ flip)) ** 2
                best = min(best, cost)
                hit = 0.5 if margin == 0 else float((margin > 0) == label)
                correct = max(correct, hit)
            loss[arm, j] = best
            hits[arm, j] = correct
    return loss, hits


class AmplitudeBoundTest(unittest.TestCase):
    def test_independent_display_enumeration(self):
        args = fixture()
        for scale in (0.0, 0.25, 2.0, 8.0):
            with self.subTest(scale=scale):
                out = m.limits(*args, scale)
                costs, hits = exhaustive(*args, scale)
                tool = costs.reshape(3, 12, 4).mean(axis=2)
                np.testing.assert_allclose(out["cost"], costs, atol=1e-14, rtol=0)
                np.testing.assert_allclose(out["tool"], tool, atol=1e-14, rtol=0)
                np.testing.assert_allclose(out["toolGain"], tool[0] - tool, atol=1e-14)
                np.testing.assert_allclose(out["mean"], costs.mean(axis=1))
                np.testing.assert_allclose(
                    out["gain"], (costs[0] - costs).mean(1), atol=1e-14
                )
                np.testing.assert_array_equal(out["hits"], hits)
                np.testing.assert_array_equal(out["correct"], hits.sum(1))
                self.assertTrue((np.diff(out["cost"], axis=0) <= 1e-14).all())
                self.assertTrue((np.diff(out["hits"], axis=0) >= 0).all())
                self.assertTrue(
                    (out["choice"] < np.array([1, 3, 5])[:, None, None]).all()
                )

    def test_ties_and_only_swapped_options_can_help(self):
        perm = np.arange(224)
        lo = np.zeros((3, 224, 2))
        hi = lo.copy()
        truth = (np.arange(48) % 2).astype(np.uint8)
        mask = np.zeros(48, dtype=bool)
        sign = 2 * truth.astype(float) - 1
        lo[2, 128::2, 0] = sign
        hi[2, 129::2, 0] = -3 * sign
        out = m.limits(lo, hi, perm, truth, mask, 1.0)
        np.testing.assert_array_equal(out["correct"], [24, 24, 48])
        np.testing.assert_array_equal(out["choice"][:2], 0)
        np.testing.assert_array_equal(out["choice"][2], np.tile([3, 4], (48, 1)))
        np.testing.assert_array_equal(out["score"][2], 2 * sign)
        np.testing.assert_allclose(out["prob"][2], 1 / (1 + np.exp(-2 * sign)))

    def test_development_outputs_do_not_enter_selection(self):
        lo, hi, perm, truth, mask = fixture()
        expected = m.limits(lo, hi, perm, truth, mask, 1.0)
        for x in (lo, hi):
            x[:, perm < 128] = 1e6
        actual = m.limits(lo, hi, perm, truth, mask, 1.0)
        for k in expected:
            np.testing.assert_array_equal(actual[k], expected[k])

    def test_rejects_bad_controls_and_contracts(self):
        lo, hi, perm, truth, mask = fixture()
        changed = hi.copy()
        changed[1, 0, 0] += 0.01
        args = [lo, hi, perm, truth, mask, 1.0]
        for i, invalid in enumerate(
            (
                np.full_like(lo, np.inf),
                changed,
                np.zeros_like(perm),
                np.full_like(truth, 2),
                np.ones_like(mask),
                -1.0,
            )
        ):
            trial = args.copy()
            trial[i] = invalid
            with self.subTest(index=i), self.assertRaises(ValueError):
                m.limits(*trial)
