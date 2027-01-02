import unittest

import numpy as np
import rtm_repair_memosymmetry_policy as p


class TestMerge(unittest.TestCase):
    def test_flips(self):
        x = np.tile(np.eye(2), (64, 2, 2, 1, 1))
        z = p.direct(x)
        np.testing.assert_array_equal(z[0], [1, -1, -1, 1])
        np.testing.assert_array_equal(z[1], -z[0])
        np.testing.assert_array_equal(z[3], z[0])

    def test_additive(self):
        raw = np.random.default_rng(123).normal(size=(4, 8, 1024, 2))
        base = np.random.default_rng(843).normal(size=(1024, 2))
        raw[:, 0] = raw[:, 1] + raw[:, 2] - base
        blank = np.zeros((512, 4))
        z = p.assemble(
            base, raw, blank, blank, blank, np.zeros((4, 2, 1024, 2)), raw[:, 0]
        )
        np.testing.assert_allclose(z[..., 10], 0, atol=1.0e-12)
        np.testing.assert_allclose(z[..., 0], z[..., 2], atol=1.0e-12)
        np.testing.assert_allclose(z[..., 0] + z[..., 13], z[..., 14], atol=1.0e-12)
        np.testing.assert_allclose(z[..., 18], z[..., 0])
        np.testing.assert_allclose(z[..., 19], z[..., 14])

    def test_block_missing(self):
        with self.assertRaises(ValueError):
            p.audit({}, {"logits": np.zeros((2,))})

    def test_product(self):
        side = np.zeros((4, 2, 1024, 2))
        side[:, 0, :, 0] = 1.0e3
        side[:, 0, ::2, 1] = 1.0e3
        side[:, 0, 1::2, 1] = -1.0e3
        np.testing.assert_array_equal(p.prior.product(side), 0.0)
        side[:, 0, 1::2, 1] = 0.0
        np.testing.assert_array_equal(p.prior.product(side), 0.5)

    def test_priority(self):
        x = np.tile(np.eye(2), (64, 2, 2, 1, 1))
        y = np.zeros_like(x)
        y[:, 0, 0] = x[:, 0, 0, ::-1]
        y[:, 0, 1] = x[:, 0, 1]
        np.testing.assert_array_equal(p.direct(y, x), -p.direct(x))
        np.testing.assert_array_equal(p.direct(y), 0.0)

    def test_one_display(self):
        r = {"logits": np.zeros((4, 8, 1024, 2)), "fixedLogits": np.zeros((4, 1024, 2))}
        r["logits"][:, 0, :, 1] = 1
        r["fixedLogits"][:, :, 0] = 1
        np.testing.assert_array_equal(p.singles(r)[:, 0, 0], [-1, 0, 1])
