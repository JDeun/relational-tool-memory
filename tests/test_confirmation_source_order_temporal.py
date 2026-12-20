import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_temporal as m


class TestTemporal(unittest.TestCase):
    def test_transitions(self):
        w, s = m.draw(np.random.default_rng(44), np.array([0.0, 1.0]), training=False)
        self.assertEqual(w.shape, (2, 11, 8))
        np.testing.assert_array_equal(s[0], s[0, 0])
        np.testing.assert_array_equal(s[1, 1:], 1 - s[1, :-1])
        np.testing.assert_array_equal(w[:, :3, 5], 2)
        for i in range(2):
            if s[i, 3]:
                np.testing.assert_array_equal(w[i, 3:, 6], w[i, 3:, 7])

    def test_guards(self):
        w, _ = m.draw(np.random.default_rng(44), [0.1], training=False)
        server = m.Server(w, m.CH)
        server.history(3)
        server.probe(3, 0, 0)
        with self.assertRaises(ValueError):
            server.probe(3, 1, 1)
        with self.assertRaises(PermissionError):
            server.targets(3)
        serve = m.Server(w, m.CH, outcomes=True)
        with self.assertRaises(PermissionError):
            serve.targets(0)
        with self.assertRaises(PermissionError):
            serve.history(3)

    def test_target_never_enters_features(self):
        x = np.array([[1, 0, 2, 0], [1, 0, 2, 1], [1, 0, 2, 2], [1, 0, 2, 3]])
        i, t, n, h = m.summarize(x)
        np.testing.assert_array_equal(i, 12)
        np.testing.assert_array_equal(t, [True, False, False, True])
        self.assertEqual(n[12], 4)
        self.assertEqual(h[12], 2)
        with self.assertRaises(ValueError):
            m.summarize(x - 1)

    def test_catalog(self):
        records = 2 * m.CATALOG[:, 0] + m.CATALOG[:, 1]
        i, t, n, h = m.summarize(np.column_stack((records, np.zeros(64, dtype=int))))
        np.testing.assert_array_equal(i, np.arange(64))
        np.testing.assert_array_equal(h, 1)
        np.testing.assert_array_equal(n, 1)
        self.assertTrue(t.all())
