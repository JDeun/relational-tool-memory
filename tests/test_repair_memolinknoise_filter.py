"""Synthetic checks for R8173, including a separate enumeration of 32 worlds."""

import unittest

import numpy as np
from rtm_repair_memolinknoise_filter import infer
from rtm_repair_memolinkstream_filter import infer as stream
from test_repair_memolinkexpand_filter import BITS, best, outcomes


def replay(prob, prior, shared, report, source, arm):
    errors = np.abs(BITS[:, 2:4] - report)
    independent = np.where(errors, 0.25, 0.75).prod(1)
    common = np.where(
        errors[:, 0] == errors[:, 1], np.where(errors[:, 0], 0.25, 0.75), 0
    )
    mix = [shared, shared, 0, 0.5, shared, None][arm]
    weight = (
        (errors.sum(1) == 0) if mix is None else mix * common + (1 - mix) * independent
    )
    mass = np.outer(prob, prior).ravel() * weight
    mass /= mass.sum()
    scores = np.full(7, -1.0)
    for q in [0, 1, 4] if arm in (1, 5) else [0, 1, 4, 5, 6]:
        column = q if q < 5 else q - 3
        payoff = sum(outcomes(mass * (BITS[:, column] == b)).max(1) for b in (0, 1))
        scores[q] = (payoff[0] + payoff[1:].mean()) / 2
    choice = best(scores)
    mass *= BITS[:, choice if choice < 5 else choice - 3] == source[choice]
    mass /= mass.sum()
    return choice, mass.reshape(4, 8).sum(0), [best(row) for row in outcomes(mass)]


class TestNoiseFilter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(317)
        cls.prob = rng.dirichlet(np.ones(4), size=8192)
        cls.prob[:16] = 0.25
        cls.count = rng.integers(9, size=8192)
        cls.calibration = rng.integers(2, size=(8192, 4, 2))
        cls.calibration[:8] = 0
        cls.calibration[8:16] = 1
        bits = BITS[np.arange(8192) % 32]
        cls.source = np.column_stack((bits, bits[:, 2:4]))
        cls.source[:, 2:4] ^= rng.integers(2, size=(8192, 2))
        cls.calls = []

        def reveal(t, choice):
            if t != len(cls.calls) or choice.shape != (8192, 6):
                raise AssertionError("Expected a single batch per step")
            cls.calls.append(choice.copy())
            return np.take_along_axis(cls.source, choice, axis=1)

        cls.x = infer(cls.prob, cls.count, cls.calibration, reveal)

    def test_budget_and_calibration(self):
        x = self.x
        np.testing.assert_array_equal(x["probe"], np.stack(self.calls, axis=-1))
        np.testing.assert_array_equal(x["probe"][..., 0], 2)
        np.testing.assert_array_equal(x["probe"][..., 1], 3)
        self.assertTrue(np.isin(x["probe"][:, [1, 5], 2], [0, 1, 4]).all())
        np.testing.assert_array_equal(
            x["answer"], self.source[np.arange(8192)[:, None, None], x["probe"]]
        )
        np.testing.assert_allclose(x["shared"][:8], 1 / (1 + 0.75**4))
        np.testing.assert_allclose(x["shared"][8:16], 1 / (1 + 0.25**4))
        mismatch = (self.calibration[..., 0] != self.calibration[..., 1]).any(1)
        np.testing.assert_array_equal(x["shared"][mismatch], 0)
        np.testing.assert_array_equal(x["risk"][:, 4], 0.5)
        np.testing.assert_array_equal(x["risk"][:, 0], x["risk"][:, 1])
        np.testing.assert_allclose(x["risk"][::256], 0.5)
        for key in ("prior", "posterior"):
            np.testing.assert_allclose(x[key].sum(-1), 1, rtol=0, atol=1e-12)

    def test_risk_after_one_noisy_pair(self):
        rates = np.array([0.25, 0.5, 0.75])
        past = 1 / (1 + 7.0 ** (8 - 2 * self.count[0]))
        historic = past * 0.875 + (1 - past) * 0.125
        novelty = historic + rates * (1 - 2 * historic)
        report = self.source[0, 2:4]
        mismatches = (BITS[:8, 2:4] != report).sum(1)
        common = np.choose(mismatches, [0.75, 0, 0.25])
        independent = np.choose(mismatches, [9, 3, 1]) / 16
        old = np.array([0.25, 0, 0, 0.25, 0, 0.5, 0, 0])
        new = np.where(old > 0, 0, 0.2)
        rule = np.outer(1 - novelty, old) + np.outer(novelty, new)
        for arm, mix in enumerate([1 / (1 + 0.75**4)] * 2 + [0, 0.5]):
            weights = rule @ (mix * common + (1 - mix) * independent)
            expected = (63 * weights @ rates / weights.sum() + 0.5) / 64
            self.assertAlmostEqual(self.x["risk"][1, arm], expected, places=13)

    def test_exact_enumeration(self):
        x = self.x
        for i in list(range(20)) + [37, 168, 300, 979, 8191]:
            for arm in range(6):
                choice, post, pred = replay(
                    self.prob[i],
                    x["prior"][i, arm],
                    x["shared"][i],
                    self.source[i, 2:4],
                    self.source[i],
                    arm,
                )
                self.assertEqual(x["probe"][i, arm, 2], choice)
                np.testing.assert_allclose(
                    x["posterior"][i, arm], post, rtol=0, atol=1e-12
                )
                self.assertEqual(x["current"][i, arm], pred[0])
                np.testing.assert_array_equal(x["future"][i, arm], pred[1:])

    def test_online_control_reproduces_stream(self):
        ref = stream(
            self.prob,
            self.count,
            lambda t, q: np.take_along_axis(self.source, q, axis=1),
        )
        for key in self.x.keys() - {"shared"}:
            np.testing.assert_allclose(
                self.x[key][:, 5], ref[key][:, 0], atol=1e-12, rtol=0
            )

    def test_causal_forecast_and_independent_streams(self):
        changed = self.source.copy()
        changed[83:256, 2:4] ^= 1
        altered = infer(
            self.prob,
            self.count,
            self.calibration,
            lambda t, q: np.take_along_axis(changed, q, axis=1),
        )
        for key in self.x:
            stop = 84 if key in ("prior", "risk") else 83
            np.testing.assert_array_equal(altered[key][:stop], self.x[key][:stop])
            np.testing.assert_array_equal(altered[key][256:], self.x[key][256:])
        self.assertTrue(np.any(altered["risk"][84:256] != self.x["risk"][84:256]))

    def test_rejects_extra_calibration(self):
        with self.assertRaises(ValueError):
            infer(self.prob, self.count, np.zeros((8192, 5, 2), int), None)
