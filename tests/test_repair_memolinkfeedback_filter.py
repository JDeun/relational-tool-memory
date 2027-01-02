"""Synthetic checks of chronology, rule inference and the two risk updates."""

import unittest

import numpy as np
from rtm_repair_memolinkfeedback_filter import infer
from test_repair_memolinkexpand_filter import BITS, best, outcomes


def _enumerate(prob, count, calibration, source, arm, steps):
    rates = [(0.25, 0.5, 0.75), (0, 0.5, 1)]
    if arm in (2, 3, 4):
        rates[1] = ((arm - 2) / 2,)
    if arm == 5:
        rates[0] = (0.5,)
    grid = np.array([(h, g) for h in rates[0] for g in rates[1]])
    w = np.full(len(grid), 1 / len(grid))
    transition = np.ones((len(grid), len(grid)))
    for k, axis in enumerate(rates):
        transition *= (grid[:, k, None] == grid[None, :, k]) * (63 / 64) + 1 / (
            64 * len(axis)
        )
    old = np.array([0.25, 0, 0, 0.25, 0, 0.5, 0, 0])
    new = np.where(old == 0, 0.2, 0)
    for t in range(steps):
        rate = w @ grid
        c = calibration[t]
        shared = (
            0 if (c[:, 0] != c[:, 1]).any() else np.prod(np.where(c[:, 0], 0.25, 0.75))
        )
        shared = shared / (shared + np.prod(np.where(c, 0.25, 0.75)))
        history = 0.125 + 0.75 / (1 + 7.0 ** (8 - 2 * count[t]))
        mismatch = (BITS[:8, 2:4] != source[t, 2:4]).sum(1)
        same = np.choose(mismatch, [0.75, 0, 0.25])
        separate = np.choose(mismatch, [9, 3, 1]) / 16
        mass = np.empty((len(grid), 32))
        for i, (h, g) in enumerate(grid):
            novel = history + (1 - 2 * history) * h
            common = shared + (1 - 2 * shared) * g
            prior = old * (1 - novel) + new * novel
            likelihood = common * same + (1 - common) * separate
            mass[i] = w[i] * np.outer(prob[t], prior * likelihood).ravel()
        loss = -np.log(mass.sum())
        mass /= mass.sum()
        scores = np.full(7, -1.0)
        bits = np.column_stack((BITS, BITS[:, 2:4]))
        for q in (0, 1, 4, 5, 6):
            gain = sum(outcomes(mass.sum(0) * (bits[:, q] == b)).max(1) for b in (0, 1))
            scores[q] = (gain[0] + gain[1:].mean()) / 2
        choice = best(scores)
        conditional = mass * (bits[:, choice] == source[t, choice])
        conditional /= conditional.sum()
        full = conditional.sum(0)
        pred = [best(row) for row in outcomes(full)]
        yield rate, loss, choice, full.reshape(4, 8).sum(0), pred
        w = (mass if arm == 1 else conditional).sum(1) @ transition


class TestFeedbackFilter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(413)
        cls.prob = rng.dirichlet(np.ones(4), size=8192)
        cls.prob[:3] = 0.25
        cls.count = rng.integers(9, size=8192)
        cls.calibration = rng.integers(2, size=(8192, 4, 2))
        cls.calibration[::3, :, 1] = cls.calibration[::3, :, 0]
        bits = BITS[np.arange(8192) % 32]
        cls.source = np.column_stack((bits, bits[:, 2:4]))
        cls.source[:, 2:4] ^= rng.integers(2, size=(8192, 2))
        cls.calls = []

        def reveal(t, step, choice):
            if (t, step) != divmod(len(cls.calls), 3) or choice.shape != (32, 6):
                raise AssertionError("Expected chronological batches of 32 streams")
            cls.calls.append(choice.copy())
            return np.take_along_axis(cls.source[t::256], choice, axis=1)

        cls.x = infer(cls.prob, cls.count, cls.calibration, reveal)

    def test_replies_and_fixed_axes(self):
        x = self.x
        self.assertEqual(len(self.calls), 768)
        np.testing.assert_array_equal(x["probe"][..., 0], 2)
        np.testing.assert_array_equal(x["probe"][..., 1], 3)
        self.assertTrue(np.isin(x["probe"][..., 2], [0, 1, 4, 5, 6]).all())
        np.testing.assert_array_equal(
            x["answer"], self.source[np.arange(8192)[:, None, None], x["probe"]]
        )
        np.testing.assert_allclose(x["risk"][:, 5, 0], 0.5, rtol=0, atol=1e-12)
        for j in range(3):
            np.testing.assert_allclose(
                x["risk"][:, 2 + j, 1], j / 2, rtol=0, atol=1e-12
            )
        np.testing.assert_allclose(x["risk"][::256, :2], 0.5)
        np.testing.assert_allclose(x["posterior"].sum(-1), 1, rtol=0, atol=1e-12)

    def test_enumeration(self):
        x = self.x
        for arm in range(6):
            expected = _enumerate(
                self.prob, self.count, self.calibration, self.source, arm, 12
            )
            for t, (rates, loss, choice, rule, pred) in enumerate(expected):
                np.testing.assert_allclose(x["risk"][t, arm], rates, atol=1e-12, rtol=0)
                self.assertAlmostEqual(x["loss"][t, arm], loss, places=12)
                self.assertEqual(x["probe"][t, arm, 2], choice)
                np.testing.assert_allclose(
                    x["posterior"][t, arm], rule, atol=1e-12, rtol=0
                )
                self.assertEqual(x["current"][t, arm], pred[0])
                np.testing.assert_array_equal(x["future"][t, arm], pred[1:])

    def test_exact_feedback_impact_and_isolation(self):
        original = self.x
        changed = self.source.copy()
        changed[32:256, [4, 5, 6]] ^= 1
        altered = infer(
            self.prob,
            self.count,
            self.calibration,
            lambda t, step, q: np.take_along_axis(changed[t::256], q, axis=1),
        )
        for key in original:
            stop = 33 if key in {"risk", "loss", "probe"} else 32
            np.testing.assert_array_equal(altered[key][:stop], original[key][:stop])
            np.testing.assert_array_equal(altered[key][256:], original[key][256:])
        for key in ("risk", "loss", "probe"):
            np.testing.assert_array_equal(altered[key][:, 1], original[key][:, 1])
        self.assertTrue(
            np.any(altered["posterior"][:, 1] != original["posterior"][:, 1])
        )
        self.assertTrue(np.any(altered["risk"][:, 0] != original["risk"][:, 0]))

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            infer(self.prob, self.count, np.zeros((8192, 5, 2), int), None)
        with self.assertRaises(ValueError):
            infer(self.prob, self.count, self.calibration, lambda t, step, q: q)
