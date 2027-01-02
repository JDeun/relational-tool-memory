"""Training-only synthetic checks of bounded and post-hoc corrections."""

import unittest

import numpy as np
from rtm_repair_memodaydory_budget import evaluate, predict
from rtm_repair_memodaydory_budgetcheck import check
from rtm_repair_memodaydory_cross import predict as earlier
from test_repair_memodaydory_cross import synthetic


class BudgetPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw, cls.y, cls.group = synthetic()
        cls.raw["norm"][:] = np.linspace(3, 17, 64)
        cls.prior = earlier(cls.raw, cls.y, cls.group)
        cls.arrays = predict(cls.raw, cls.y, cls.group, cls.prior)

    def test_realized_and_projected(self):
        audit = check(self.raw, self.y, self.group, self.arrays, self.prior)
        self.assertTrue(audit["reproduced"])
        self.assertEqual(audit["fits"], 48)
        s = self.arrays["scores"]
        np.testing.assert_array_equal(s[2, :, 1], s[2, :, 0])
        self.assertTrue((self.arrays["scale"][:2, :, 1] < 1).any())
        self.assertGreater(abs(s[:, :, 1] - s[:, :, 2]).max(), 1e-3)
        for name in ("normal", "coef", "basis", "scores", "scale"):
            with (
                self.subTest(field=name),
                self.assertRaises((ValueError, ArithmeticError, AssertionError)),
            ):
                corrupt = self.arrays[name].copy()
                corrupt.flat[-1] += 0.2
                check(
                    self.raw,
                    self.y,
                    self.group,
                    {**self.arrays, name: corrupt},
                    self.prior,
                )

    def test_no_label_or_gradient_used_to_choose_held_direction(self):
        idx = 2
        held = self.group == idx
        y = self.y.copy()
        y[held] = 1 - y[held]
        changed = {**self.raw, "pre": self.raw["pre"].copy()}
        changed["pre"][held] *= -1
        alt = predict(changed, y, self.group, self.prior)
        for key in ("coef", "normal", "basis", "iterations"):
            np.testing.assert_array_equal(alt[key][idx], self.arrays[key][idx])
        np.testing.assert_array_equal(
            alt["scale"][:, :, 2, held], self.arrays["scale"][:, :, 2, held]
        )
        np.testing.assert_array_equal(
            alt["scores"][:2, :, 2, held], self.arrays["scores"][:2, :, 2, held]
        )
        np.testing.assert_allclose(
            alt["scores"][2, :, 2, held] + self.arrays["scores"][2, :, 2, held],
            np.repeat(2 * self.raw["base"][held, None], 2, 1),
        )

    def test_gate(self):
        y = self.y.astype(float)
        sign = 2 * y - 1
        scores = np.tile(-2 * sign, (3, 2, 3, 1))
        scores[2, 0, 2] = 2 * sign

        def report():
            return evaluate(-sign, y, {"scores": scores, "scale": np.ones_like(scores)})

        self.assertTrue(report()["screen"])
        self.assertTrue(report()["aboveEveryDirect"])
        scores[1, 1, 0] = 2 * sign
        self.assertFalse(report()["aboveEveryDirect"])
        self.assertTrue(report()["screen"])
        scores[2, 1, 2] = 2 * sign
        self.assertFalse(report()["screen"])
