import unittest

import numpy as np
import rtm_repair_memoforget_score as s
from test_repair_memotransfer_policy import example


class TestRecovery(unittest.TestCase):
    def test_symmetric(self):
        ledger = s.p.prior.policy(example())
        z = s.p.policy(ledger["update"])
        v = np.zeros((2, 64, 8, 4, 20), np.int8)
        v[..., 1] = np.array(
            [
                [1 - 2 * (a ^ b ^ l ^ r) for a, b in np.ndindex(2, 2)]
                for _, l, r in np.ndindex(2, 2, 2)
            ]
        )
        y = s.evaluate({"vote": v}, z, ledger)
        np.testing.assert_allclose(y["response"][..., 0, 1], y["parity"].mean(1))
        np.testing.assert_allclose(y["response"][..., 0, 0], 0.5)
        np.testing.assert_allclose(y["parity"] - y["restore"], 0.39**2 * 0.04**2)
        np.testing.assert_allclose(y["total"][4], y["total"][4, 0])
        self.assertEqual(y["spans"].shape, (10, 3))
        np.testing.assert_array_equal(y["lag"][:, 4:], np.tile([-1, 0], (10, 1)))
        np.testing.assert_allclose(y["eight"][0], y["windows"][1, 8])

    def test_first_decision(self):
        r = np.array([[[0.5], [0.6], [0.5], [0.4], [0.6], [0.4]]])
        bounds, lag, _ = s.transitions(np.array([[0.9, 0.1, 0.1, 0.1, 0.9, 0.9]]), r, r)
        np.testing.assert_array_equal(bounds, [[0, 1, 4], [0, 4, 6]])
        np.testing.assert_array_equal(lag, [[2], [0]])
