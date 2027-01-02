import unittest

import numpy as np
import rtm_repair_memoprobe_score as p


def fixture():
    return {
        "actions": np.zeros((2, 32, 8, 8, 8, 5, 5), np.int8),
        "full": np.zeros((2, 32, 8, 8, 8, 5), np.int8),
        "pick": np.ones((32, 8, 8), np.int8),
        "margin": np.zeros((32, 2, 8)),
        "bank": np.broadcast_to(np.arange(8), (8, 2, 8)).copy(),
    }


class TestScore(unittest.TestCase):
    def test_blind(self):
        z = fixture()
        y = p.evaluate(z)
        np.testing.assert_array_equal(y["expected"], 0.5)
        np.testing.assert_array_equal(y["p"], 1.0)
        np.testing.assert_array_equal(y["detect"][:, 0], [0, 0.5, 1])
        self.assertFalse(y["passed"].any())

    def test_collision(self):
        z = fixture()
        z["bank"][:, 0] = 1
        z["pick"][:] = 2
        x = p.evaluate(z)["detect"]
        np.testing.assert_array_equal(x[:, 0], 0)
        np.testing.assert_array_equal(x[:, 1], [0, 0.25, 0.5])
        np.testing.assert_array_equal(x[:, 3], [0, 0.5, 1])

    def test_confirmed(self):
        z = fixture()
        z["actions"][..., 3] = np.array([1, -1] * 4)[:, None, None]
        z["actions"][..., 4] = np.array([1, -1] * 4)[:, None]
        z["margin"][:] = [1, -1] * 4
        y = p.evaluate(z)
        np.testing.assert_array_equal(y["byCause"][:, :, [5, 12]], 1.0)
        np.testing.assert_array_equal(y["expected"][:, 0], y["expected"][:, 2])

    def test_gate(self):
        points = np.zeros((2, 32, 8, 3, 15), np.int64)
        points[..., 0] = p.DEN // 3
        y = p.decision(points)
        self.assertTrue(y["passed"].all())
        self.assertEqual(y["jointP"], 2 / 256)
        points[1, ..., 1] = p.DEN // 3
        y = p.decision(points)
        self.assertEqual(y["jointP"], 1)
        self.assertFalse(y["passed"].all())
