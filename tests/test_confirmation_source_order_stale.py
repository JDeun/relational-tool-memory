import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_stale as m


class TestStale(unittest.TestCase):
    def setUp(self):
        self.model = (
            np.broadcast_to([10.0, 0.0, 0.0, 10.0], (2, 3, 9, 4)),
            np.zeros((2, 3, 9)),
        )
        self.obs = np.array(
            [
                [
                    m.tools.apply(m.tools.ORDERS[k], "|".join(m.tools.parts(m.CH[0])))
                    for k in (0, 0, 1, 1, 0, 4)
                ]
            ]
            * 2
        )

    def test_paired_actions_and_response_isolation(self):
        calls = []

        def get(i, j, k):
            calls.append((i, j, k))
            return m.OPTIONS[k][m.transfer.CODES[4 if j == i else j, k]]

        v, n = m.predict(self.model, self.obs, get)
        self.assertEqual(n, 2)
        self.assertEqual(len(calls), 4)
        np.testing.assert_array_equal(v["action"][0], v["action"][1])
        for arm, truth in (
            (2, [[0, 1], [0, 0]]),
            (5, [[0, 0], [1, 0]]),
            (3, [[0.25, 0.25]] * 2),
        ):
            np.testing.assert_array_equal(v["after"][:, 0, 0, arm], truth)
        np.testing.assert_array_equal(v["after"][..., 2, :], v["after"][..., -1, :])
        np.testing.assert_array_equal(v["after"][..., 3, :], v["after"][..., 8, :])
        np.testing.assert_array_equal(v["action"][..., 4, :], -1)

    def test_same_anchor_skips(self):
        self.obs[:, 5] = self.obs[:, 0]
        v, _ = m.predict(self.model, self.obs, lambda *x: self.fail("extra call"))
        np.testing.assert_array_equal(v["after"], 0)

    def test_invalid_reply(self):
        with self.assertRaises(ValueError):
            m.predict(self.model, self.obs, lambda *x: "unexpected")
