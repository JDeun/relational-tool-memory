import unittest

import numpy as np
from rtm_repair_memofollow_direct import direct
from rtm_repair_memofollow_features import coefficients
from rtm_repair_memofollow_verify import direct_scores, signed


class Crosscheck(unittest.TestCase):
    def test_projection_and_profiles(self):
        rng = np.random.default_rng(456)
        cases = np.array([[0, s // 2 % 2, 1, 1 - s % 2, s // 4] for s in range(8)])
        b = np.stack([rng.permutation(cases) for _ in range(256)])
        t = ((signed(b[:128])[np.arange(128), :, np.arange(128) % 4] + 1) // 2).astype(
            int
        )
        e = rng.normal(size=(256, 40))
        a = direct_scores({"bits": b, "train": t}, e, coefficients(e, b, t))
        np.testing.assert_allclose(a[..., 1:], direct(e, b, t), rtol=0, atol=1e-11)
        np.testing.assert_allclose(a[..., 0], a[..., 3], rtol=0, atol=1e-11)
