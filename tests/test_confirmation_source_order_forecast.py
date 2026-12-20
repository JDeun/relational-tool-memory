import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_forecast as s


class TestOrderForecast(unittest.TestCase):
    def setUp(self):
        self.table = np.zeros((2, 3, 9, 36))
        c = s.data.CODES
        self.old = c[[0, 0, 2, 2, 0]]
        self.now = c[4]
        self.labels = np.array([0, 0, 2, 2, 0, 4])
        self.texts = tuple(
            "|".join(
                p[int(x)] for p, x in zip(s.native.options("7"), c[j], strict=True)
            )
            for j in self.labels
        )

    def test_cost_rule(self):
        q = s.links(self.table, self.old)
        a = s.decisions(self.old, self.now, q)
        np.testing.assert_array_equal(a[:, :, :7], -1)
        np.testing.assert_array_equal(a[:, :, 7, 0], 0)
        np.testing.assert_array_equal(a[:, :, 8:], -1)
        np.testing.assert_array_equal(s.decisions(self.old, self.old[0], q), -1)

    def test_changed(self):
        calls = []

        def reply(peer, pair):
            calls.append((peer, pair))
            return s.native.options("9")[pair][self.now[pair]]

        x = s.predict(self.table, self.texts, reply)
        self.assertEqual(len(calls), 1)
        y = x["after"][0, 0, 7]
        np.testing.assert_array_equal(y.argmax(-1), [2, 4])
        np.testing.assert_array_equal(x["shared"][:, :, 7], 1.0)
        np.testing.assert_array_equal(x["after"], x["restored"])
        np.testing.assert_array_equal(
            x["corrupted"][:, :, 7], x["after"][:, :, 7, ::-1]
        )

    def test_anchor_only(self):
        x = s.predict(
            self.table,
            self.texts,
            lambda j, k: s.native.options("9")[k][self.old[1 + j, k]],
        )
        np.testing.assert_array_equal(x["shared"][:, :, 7], 0)
        np.testing.assert_array_equal(x["after"][0, 0, 7].argmax(-1), [2, 0])
        with self.assertRaises(ValueError):
            s.predict(self.table, self.texts, lambda j, k: "unregistered")

    def test_no_change(self):
        obs = (*self.texts[:-1], self.texts[0])
        v = s.predict(self.table, obs, lambda j, k: self.fail("Probe without change"))
        np.testing.assert_array_equal(v["shared"], 0.0)
        np.testing.assert_array_equal(v["before"], v["after"])

    def test_random_links(self):
        p = np.random.default_rng(5705).normal(size=self.table.shape)
        p[:, :, -1] = p[:, :, 0]
        result = s.predict(
            p, self.texts, lambda j, k: s.native.options("9")[k][self.old[j + 1, k]]
        )
        np.testing.assert_array_equal(result["restored"], result["after"])
