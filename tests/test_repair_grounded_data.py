import unittest

import numpy as np
from rtm_repair_grounded_data import challenge, design, fit


class Panel(unittest.TestCase):
    def test_assignments_and_history(self):
        old = {
            "example": np.array(["old"]),
            "historyExample": np.array(["history"]),
            "beta": np.arange(20),
            "general": np.arange(24),
        }
        result = challenge(old)
        np.testing.assert_array_equal(result["beta"], old["beta"])
        idx = result["index"]
        np.testing.assert_array_equal(
            np.unique(idx, axis=0, return_counts=True)[1], np.full(32, 4)
        )
        np.testing.assert_array_equal(
            np.sort(result["order"], axis=1),
            4 * (2 * idx[:, 0] + idx[:, 1])[:, None] + np.arange(4),
        )
        self.assertEqual(result["gram"].shape, (16, 4, 4, 4))
        self.assertEqual(result["cross"].shape, (128, 4, 4))
        with self.assertRaisesRegex(ValueError, "Repeated"):
            challenge(result)

    def test_symmetry(self):
        data = challenge(
            {
                "example": np.array(["example"]),
                "historyExample": np.array(["old"]),
                "beta": np.arange(20),
                "general": np.arange(24),
            }
        )
        h = np.random.default_rng(7300).normal(size=(128, 2, 5, 7)).astype("f")
        x = design(data, h)
        np.testing.assert_allclose(x, -design({**data, "receipt": -data["receipt"]}, h))
        np.testing.assert_allclose(np.linalg.norm(x, axis=-1), 1)
        target = np.repeat(
            (1 - 2 * data["index"][:, 2, None]) * np.array([1, -1]), 2, axis=1
        )
        w = fit([(data, h)])
        a = x.reshape(-1, 7)
        np.testing.assert_allclose(a.T @ (a @ w - target.ravel()), -8 * w)
        with self.assertRaises(ValueError):
            design(data, h * 0)
