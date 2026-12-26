import unittest

import numpy as np
import rtm_repair_memoprior_score as s


def synthetic():
    w, a, b = np.indices((2, 2, 2))
    votes = np.stack([np.zeros_like(w), 1 - 2 * (w ^ a), 1 - 2 * (w ^ b)], axis=-1)
    plan = np.array(
        [[[s.p.action(i, j, t) for t in (2, 1)] for j in range(5)] for i in range(5)]
    )
    return {
        "votes": np.broadcast_to(votes, (3, 32, 2, 2, 2, 2, 2, 2, 2, 3)),
        "plan": plan,
        "methods": s.p.METHODS,
        "groups": np.arange(32).reshape(4, 8).T,
        "rates": s.p.RATES,
        "disagreements": np.broadcast_to([0, 1], (8, 4, 2, 2, 2)),
    }


class TransferTest(unittest.TestCase):
    def test_reversal(self):
        a = s.evaluate(synthetic())
        self.assertEqual(a["expected"].shape, (3, 2, 5, 6))
        np.testing.assert_allclose(a["expected"][0, 0, 0, 2:], [0.5, 0.95, 0.65, 0.95])
        np.testing.assert_allclose(a["expected"][0, 1, 0, 2:], [0.5, 0.65, 0.95, 0.95])
        self.assertGreater(a["means"][0, 0, 0], a["means"][0, 1, 0])

    def test_plan(self):
        z = synthetic()
        np.testing.assert_allclose(
            s.allocation(z["plan"], 0, 1), [[0, 1, 0], [0, 1, 0]]
        )
        z["groups"] = z["groups"][::-1]
        with self.assertRaises(ValueError):
            s.evaluate(z)

    def test_cross(self):
        np.testing.assert_allclose(
            s.crossing(np.array([[0.1, -0.3], [0.1, 0.2], [0.0, 0.0], [0.3, -0.1]])),
            [0.25, -1, -1, 0.75],
        )
