"""Compare weighted split estimates and leave-one-out extrema with brute force."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_response_panel_influence as policy


class Influence(unittest.TestCase):
    def test_omissions(self):
        rng = np.random.default_rng(285401)
        num = rng.normal(size=(5, 12))
        den = rng.integers(1, 65, size=num.shape)
        got = policy.influence(num, den)
        for k, axis in (("history", None), ("trial", 0)):
            count = num.size if axis is None else len(num)
            expected = np.array(
                [
                    np.delete(num, j, axis).sum() / np.delete(den, j, axis).sum()
                    for j in range(count)
                ]
            )
            self.assertAlmostEqual(got[k]["min"], expected.min())
            self.assertAlmostEqual(got[k]["max"], expected.max())
            self.assertEqual(got[k]["flips"], int((expected * num.sum() < 0).sum()))
        self.assertAlmostEqual(
            got["topFiveShare"], sum(sorted(num.ravel())[-5:]) / num.clip(min=0).sum()
        )

    def test_path_conditioning(self):
        rng = np.random.default_rng(285402)
        p = rng.random((2, 3, 7, 4, 9))
        y = rng.integers(2, size=(7, 9))
        wrong = rng.random((2, 7, 4)) > 0.6
        w = np.array([0.5, 0.3, 0.1, 0.1])
        masks = rng.random((2, 7, 9)) > 0.3
        q = policy.paths(p, wrong)
        losses = (q - y[:, None, :]) ** 2
        gain = np.einsum("sahpt,p,rht->sarh", losses[:, 1:] - losses[:, :1], w, masks)
        n, d = policy.split(gain, masks.sum(-1), wrong, w)
        for i, j, g, r, h in np.ndindex(n.shape):
            paths = np.where(wrong[i, h] == g)[0]
            a = b = 0.0
            for t in np.where(masks[r, h])[0]:
                for k in paths:
                    a += w[k] * (
                        (p[i, j + 1, h, k, t] - y[h, t]) ** 2
                        - (p[i, 0, h, k, t] - y[h, t]) ** 2
                    )
                    b += w[k]
            self.assertAlmostEqual(n[i, j, g, r, h], a)
            self.assertAlmostEqual(d[i, g, r, h], b)


if __name__ == "__main__":
    unittest.main()
