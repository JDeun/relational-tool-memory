import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_stop_forecast as f


class TestLocalStops(unittest.TestCase):
    def test_masked_verification(self):
        policy = np.zeros((*f.SHAPE, 4, 9, 9, 13), bool)
        policy[:, :, 1:, :, :8] = True
        table = np.full((2, 3, 2, 32), 0.5)
        calls = []

        def fetch(i, action, index=0):
            calls.append((action, index))
            if action == "history":
                return [0, 0] * 12
            if action == "verify":
                return [1, 0]
            if action == "reports":
                return [9, 0, 1] + [0, 1, 1, 0] * 9
            if action == "probe":
                return [1]
            raise AssertionError("Outcome leak")

        a, b = f.episode(policy, table, 0, fetch)
        self.assertEqual(calls[9], ("reports", 0))
        self.assertEqual(len(calls), 11)
        self.assertTrue((a["depth"][..., 0] == 0).all())
        self.assertTrue((a["depth"][..., 1:] == 8).all())
        self.assertTrue((a["hits"] == 4).all())
        self.assertTrue((b["before"][..., 0] == 0.5).all())
        self.assertTrue((b["inspect"][..., 0]).all())

    def test_exact_projection(self):
        state = np.array([0, 4, 8]).reshape(1, 1, 3)
        j = np.array([3, 4, 10]).reshape(1, 1, 3)
        k = np.array([2.0, 4.7, 7.1]).reshape(1, 1, 1, 3)
        p = f.predict(k, 9, 3, j, state).ravel()
        for i, s in enumerate(state.ravel()):
            ref = f.old.paid.forecast(9, k.ravel(), int(s))
            self.assertAlmostEqual(p[i], ref[i, 3, j.ravel()[i]], places=13)

    def test_malformed(self):
        with self.assertRaises(ValueError):
            f.unpack([9, 1, 0] + [0] * 35, 1)
        with self.assertRaises(ValueError):
            f.votes(np.zeros((2, 3, 2, 32)), 1, f.unpack([9, 1, 1] + [1] * 36, 1))

    def test_mapping(self):
        idx = np.arange(32)
        base = ((idx >> 1) ^ idx) % 2
        table = np.broadcast_to(base, (2, 3, 2, 32))
        q = f.unpack([9, 0, 1] + [1, 0, 0, 1] * 7 + [0, 0, 1, 1] * 2, 1)
        np.testing.assert_array_equal(f.votes(table, 3, q), 2)
