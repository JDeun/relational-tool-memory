import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_transfer as s


class TestTransferForecast(unittest.TestCase):
    def setUp(self):
        self.parts = np.zeros((2, 3, 9, 4))
        self.parts[:, :, :, 0] = 2.0
        self.parts[:, :, :, 3] = 2.0
        self.bias = np.zeros((2, 3, 9))
        self.model = (self.parts, self.bias)
        self.idx = [0, 23, 0, 0, 23, 5]
        self.old = s.CODES[self.idx[:5]]
        self.now = s.CODES[5]
        self.obs = [
            "|".join(
                p[b] for p, b in zip(s.tools.options("2"), s.CODES[i], strict=True)
            )
            for i in self.idx
        ]

    def test_unique(self):
        self.assertEqual(len(s.LOOKUP), 24)
        for i, text in zip(self.idx, self.obs, strict=True):
            self.assertEqual(s.decode("2", text), i)

    def test_branch(self):
        calls = []

        def fetch(j, k):
            calls.append((j, k))
            return s.tools.options("5")[k][self.now[k]]

        x = s.predict(self.model, self.obs, fetch)
        self.assertEqual(len(calls), 1)
        np.testing.assert_array_equal(x["action"][:, :, 0, 0], 1)
        np.testing.assert_array_equal(x["after"][:, :, 7, 0], 1.0)
        np.testing.assert_array_equal(x["after"], x["restored"])
        np.testing.assert_allclose(x["after"], x["corrupted"][..., ::-1], atol=1e-13)
        self.assertTrue((x["action"][:, :, -1] == -1).all())

    def test_skip(self):
        self.obs[-1] = self.obs[0]
        x = s.predict(
            self.model, self.obs, lambda j, k: self.fail("Unexpected request")
        )
        np.testing.assert_array_equal(x["after"], 0.0)
        np.testing.assert_array_equal(x["action"], -1)

    def test_held(self):
        x = s.predict(
            self.model,
            self.obs,
            lambda j, k: s.tools.options("5")[k][self.old[1 + j, k]],
        )
        np.testing.assert_array_equal(x["after"][:, :, 7], 0.0)
        self.assertTrue((x["after"][:, :, 0] < 0.001).all())
