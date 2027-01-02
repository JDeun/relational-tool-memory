import unittest

import numpy as np
import rtm_repair_memojoin_policy as p


class TestMerge(unittest.TestCase):
    def test_flips(self):
        x = np.tile(np.eye(2), (32, 2, 2, 1, 1))
        z = p.direct(x)
        np.testing.assert_array_equal(z[0], [1, -1, -1, 1])
        np.testing.assert_array_equal(z[1], -z[0])
        np.testing.assert_array_equal(z[3], z[0])

    def test_additive(self):
        raw = np.random.default_rng(123).normal(size=(4, 7, 512, 2))
        base = np.random.default_rng(843).normal(size=(512, 2))
        raw[:, 0] = raw[:, 1] + raw[:, 2] - base
        blank = np.zeros((256, 4))
        z = p.assemble(base, raw, blank, blank)
        np.testing.assert_allclose(z[..., 8], 0, atol=1.0e-12)
        np.testing.assert_allclose(z[..., 0], z[..., 1], atol=1.0e-12)
        np.testing.assert_allclose(z[..., 0] + z[..., 11], z[..., 12], atol=1.0e-12)

    def test_block_missing(self):
        with self.assertRaises(ValueError):
            p.audit({}, {"logits": np.zeros((2,))})
