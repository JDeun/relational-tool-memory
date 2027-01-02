"""Check the sign identity, paired replay and memory restoration independently."""

import unittest

import numpy as np
import rtm_repair_memodayresidualsign_data as d
import rtm_repair_memodayresidualsign_verify as audit
from rtm_repair_memodayresidualsign_policy import opposite
from rtm_repair_memodayresidualsign_score import grade


class ResidualTest(unittest.TestCase):
    def test_swiglu_identity(self):
        rng = np.random.default_rng(55)
        v = rng.normal(size=(6, 4, 7))
        gate, up, down = [
            rng.normal(size=shape) for shape in [(7, 11), (7, 11), (11, 7)]
        ]

        def block(x):
            norm = x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)
            t = norm @ gate
            prod = t * (norm @ up)
            return x + (prod / (1 + np.exp(-t))) @ down, prod

        y, p = block(v)
        neg, _ = block(-v)
        np.testing.assert_allclose(y + neg, p @ down, atol=1e-12)
        heads = {
            "zero_loc": rng.normal(size=(2, 7)),
            "zero_sd": np.exp(rng.normal(size=(2, 7))),
            "zero_w": rng.normal(size=(2, 7)),
            "zero_bias": rng.normal(size=2),
        }
        w, b = audit._affine(heads, "zero")
        lang = np.arange(6) % 2

        def project(x):
            return (x * w[lang, None]).sum(-1)

        est = opposite(project(y) + b[lang, None], project(p @ down), heads)
        np.testing.assert_allclose(est, project(neg) + b[lang, None], atol=1e-12)

    def test_expected_directions(self):
        bank = d.read(9178)
        signs = audit._join(bank)
        np.testing.assert_array_equal(d.labels(), audit._labels(bank))
        self.assertEqual(np.sum(signs[0, 0] != signs[1, 0]), 32)
        bank["right"][0, 0, 0, 0, 1] ^= 1
        with self.assertRaises(AssertionError):
            audit._join(bank)

    def test_negative_controls(self):
        p = d.read(9182)
        r = d.read(9181)
        s = grade(p, d.labels(), r)
        self.assertFalse(s["unique"])
        p["scores"][0, 10, 0, 0, 0] += 0.02
        z = grade(p, d.labels(), r)
        self.assertFalse(z["stable"])
        self.assertFalse(z["useful"])
        self.assertFalse(z["improved"])
        self.assertGreater(z["maxError"][0], 0.01)
        r["errors"][0, 1] = 0.1
        with self.assertRaises(ValueError):
            grade(p, d.labels(), r)
