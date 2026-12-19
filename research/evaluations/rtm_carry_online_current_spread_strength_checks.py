"""R2693. Reader versus response strength under a shared switch."""

import unittest

import numpy as np
import rtm_carry_online_current_spread_strength as run


class Strength(unittest.TestCase):
    def test_equal_strength(self):
        v = {
            k: np.array([[0.75, 0.75], [0.75, 0.75]])
            for k in (*run.names, "direct", "relationOff")
        }
        v.update(
            none=np.zeros((2, 2)), local=np.ones((2, 2)), full=np.full((2, 2), 0.5)
        )
        p = np.array([0.2, 0.8])
        u = {"internal": np.arange(8) / 8, "direct": np.ones(8)}
        out, flag, x = run.combine(v, p, u)
        self.assertTrue(flag.all())
        np.testing.assert_array_equal(x, [[0.125, 0.75]] * 2)
        for k in run.names:
            np.testing.assert_array_equal(out[k], out["same"])
        self.assertTrue((out["direct"] > out["same"]).all())

    def test_attribution(self):
        name = run.names[0]
        risk = {
            k: np.array([a])
            for k, a in zip(
                (name, "full", "relationOff", "direct", "same", "original/" + name),
                [0.5, 0.4, 0.6, 0.2, 0.3, 0.9],
                strict=True,
            )
        }
        d = run.contrasts(risk, name)
        self.assertAlmostEqual(float(d["same"][0]), -0.2)
        self.assertAlmostEqual(float(d["direct"][0] - d["same"][0]), -0.1)
        self.assertAlmostEqual(float(d["original"][0]), 0.4)


if __name__ == "__main__":
    unittest.main()
