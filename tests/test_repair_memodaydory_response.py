"""Only synthetic features and group labels. No model or physical panel."""

import unittest

import numpy as np
from rtm_repair_memodaydory_budget import predict as writer
from rtm_repair_memodaydory_cross import predict as old
from rtm_repair_memodaydory_response import evaluate, predict
from rtm_repair_memodaydory_responsecheck import verify
from test_repair_memodaydory_cross import synthetic


class TestResponse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw, y, group = synthetic()
        raw["norm"][:] = np.linspace(3.0, 17.0, 64)
        cls.prior = writer(raw, y, group, old(raw, y, group))
        cls.raw, cls.y, cls.group = raw, y, group
        cls.inputs = {k: cls.prior[k] for k in ("basis", "coef")}
        cls.arrays = predict(raw, group, cls.inputs)

    def test_hidden_derivative_and_normal_equation(self):
        held = self.group == 6
        altered = self.raw["pre"].copy()
        altered[held] *= -10
        other = predict({**self.raw, "pre": altered}, self.group, self.inputs)
        for k in ("step", "response"):
            np.testing.assert_array_equal(other[k][:, held], self.arrays[k][:, held])
        np.testing.assert_array_equal(
            other["scores"][:, :, held], self.arrays["scores"][:, :, held]
        )
        d = self.raw["pre"].shape[1]
        u = self.raw["x"][:, :d].astype(float)
        g = self.raw["pre"][~held] @ self.prior["basis"][6].T
        m = u[~held]
        b = np.linalg.solve(m.T @ m + 0.1 * np.eye(d), m.T @ g)
        np.testing.assert_allclose(
            self.arrays["response"][1, held], u[held] @ b, atol=1e-10
        )

    def test_replay_and_tamper(self):
        a = self.arrays
        self.assertTrue(verify(self.raw, self.group, self.prior, a)["reproduced"])
        for k in a:
            corrupt = a[k].copy()
            corrupt.flat[-1] += 0.2
            with (
                self.subTest(k=k),
                self.assertRaises((AssertionError, ValueError, ArithmeticError)),
            ):
                verify(self.raw, self.group, self.prior, {**a, k: corrupt})

    def test_threshold(self):
        y = self.y
        sign = 2 * y - 1
        prior = {"scores": np.tile(sign, (3, 2, 3, 1))}
        arrays = {"scores": np.tile(sign, (2, 2, 1))}

        def report():
            return evaluate(sign, y, prior, arrays)

        self.assertEqual(report()["fp32Bytes"][1], [49184, 98320, 98320])
        self.assertTrue(report()["keepDirect"])
        arrays["scores"][1, 1, 0] *= -1
        self.assertTrue(report()["keepDirect"])
        arrays["scores"][1, 1, 1] *= -1
        self.assertFalse(report()["keepDirect"])
