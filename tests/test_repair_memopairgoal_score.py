import unittest

import numpy as np
import rtm_repair_memopairgoal_score as s


class TestScore(unittest.TestCase):
    def test_relation_reversal(self):
        x = np.broadcast_to(s.target()[None, ..., None], (2, 4, 1024, 24))
        t = np.array([[[[1, 1], [0, 0]]]], np.int8)
        chosen = np.repeat(t[..., None, :], 3, axis=-2)
        chosen[..., 1, 0] ^= 1
        chosen[..., 2, :] ^= 1
        flip = np.zeros(chosen.shape[:-1], bool)
        a = s.decode(x, t, chosen, flip)
        np.testing.assert_array_equal(a[0, :, 0, 0], [1, 0, 1])
        np.testing.assert_allclose(s.decode(x, t, chosen, ~flip), 1 - a)

    def test_tamper(self):
        rng = np.random.default_rng(867)
        truth = rng.integers(0, 2, (4, 16, 2), dtype=np.int8)
        z = dict(
            zip(
                ("pick", "double", "observed", "reverse", "estimate"),
                (a[None] for a in s.p.compare(truth[:, 0], truth)),
                strict=True,
            )
        )
        z["truth"] = truth[None]
        s.check(z)
        z["reverse"][0, 0, 0, 0] = True
        with self.assertRaises(ValueError):
            s.check(z)

    def test_ties(self):
        t = np.ones((1, 1, 2, 2), np.int8)
        f = np.ones((1, 1, 2, 1), bool)
        np.testing.assert_allclose(
            s.decode(np.zeros((2, 4, 1024, 24), np.int8), t, t[..., None, :], f), 0.5
        )
