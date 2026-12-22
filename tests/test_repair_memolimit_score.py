import unittest

import numpy as np
import rtm_repair_memolimit_score as s


class BoundTest(unittest.TestCase):
    def test_known(self):
        a = np.array([[[1, 0, 1], [-1, 1, 1], [0, 1, -1]]])
        r = s.summarize(a, np.ones((1, 3)), np.zeros((1, 3), bool))
        np.testing.assert_allclose(r["distance"], 2 / 3)
        np.testing.assert_allclose(r["oracleGain"], 0.5)
        with self.assertRaises(ValueError):
            s.summarize(a, np.ones((1, 3)), np.ones((1, 3), bool))

    def test_gate(self):
        a = np.zeros((2, 32, 2, 2, 2, 2, 2, 4), np.int8)
        a[..., 0] = [-1, 1]
        a[..., 1] = [1, -1]
        z = {
            "choice": a,
            "certified": np.zeros(a.shape[:-1], bool),
            "gate": np.zeros(a.shape[:-3], bool),
        }
        r = s.evaluate(z)
        np.testing.assert_array_equal(r["distance"], [[0, 1], [0, 1]])
        self.assertTrue(r["ceiling"].all())
        z["gate"][:] = True
        r = s.evaluate(z)
        np.testing.assert_array_equal(r["accuracy"][:, 0, 0], 0.25)
        np.testing.assert_array_equal(r["accuracy"][:, 0, 1], 0.75)
        np.testing.assert_array_equal(r["oracleGain"][:, 1], 1.0)
        self.assertFalse(r["ceiling"].any())
