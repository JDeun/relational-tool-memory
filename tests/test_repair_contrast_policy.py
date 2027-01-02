import unittest

import numpy as np
import rtm_repair_contrast_policy as m
import rtm_repair_contrast_verify as audit


class Policy(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(6828)
        self.a = {
            "hidden": rng.normal(size=(96, 2, 2, 3, 8)).astype(np.float32),
            "logits": rng.normal(size=(96, 2, 2, 2)).astype(np.float32),
        }
        g = np.arange(48).reshape(12, 4)
        self.args = (rng.random(48), g, g.repeat(4, axis=0), np.full((48, 4), 0.25))

    def test_independent_solver(self):
        out = m.read(self.a, *self.args)
        ref = audit.retrieve(self.a, *self.args)
        for k, v in zip(("z", "weight", "probability"), ref, strict=True):
            np.testing.assert_allclose(out[k], v, rtol=0, atol=1e-12)

    def test_single_new_query(self):
        baseline = m.read(self.a, *self.args)
        self.a["hidden"][49:] *= -1
        self.a["logits"][49:] *= 2
        modified = m.read(self.a, *self.args)
        np.testing.assert_array_equal(
            baseline["probability"][:, 0], modified["probability"][:, 0]
        )

    def test_both_operator_properties(self):
        x = self.a["hidden"]
        np.testing.assert_array_equal(m.difference(x), -m.difference(x[:, ::-1]))
        np.testing.assert_array_equal(m.difference(x), -m.difference(x[:, :, ::-1]))
        with self.assertRaises(ValueError):
            m.project(np.zeros((96, 1, 8)), np.ones(48))
        with self.assertRaises(ValueError):
            m.difference(x[:, :1])
