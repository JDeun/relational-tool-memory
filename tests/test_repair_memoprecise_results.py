"""Certified domain comparisons and score identities for R7882 to R7899."""

import unittest

import numpy as np
from rtm_repair_memocalc_policy import paired, sign
from test_repair_memofield_results import confirm, get


def same(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-12)


class Results(unittest.TestCase):
    def test_numeric(self):
        y = get(7886)
        g = y["groups"]
        c = g[:, :, 0]
        d = y["corrections"]
        net = d[..., 1] - d[..., 0]
        same(net, d[..., 2] - d[..., 3])
        same(c, 0.5 + 0.375 * net.sum(2))
        same(g.mean(2), 0.15 + 0.7 * c)
        confirm(c[:, :, :1] - c[:, :, 5:6], y["adjusted"])
        confirm(
            c[:, :, :1] - c[:, :, [8, 2, 4, 3, 6, 13, 14, 15, 16]], y["againstDirect"]
        )
        confirm(c[:, :, :1] - c[:, :, [1, 7]], y["againstParts"])
        same(get(7889)["correct"].sum(1), 256 * c.mean(1))
        for n in (7883, 7884):
            r = get(n)
            self.assertEqual(r["control"].shape, (96, 4))
            # Path 5 replays the frozen tail. Path 8 was collected live.
            # A zero projection leaves exactly the saved per-row replay error.
            gap = abs(r["diagLogits"][:, 5] - r["diagLogits"][:, 8]).max(-1)
            np.testing.assert_array_equal(gap, r["replayError"][-36:])
            self.assertLessEqual(gap.max(), 0.003)
            vote = sign(paired(r["diagLogits"].reshape(18, 2, 13, 2)))
            np.testing.assert_array_equal(vote[:, 5], vote[:, 8])
            empty = (get(7882)["testKey"][..., 0, :, :19] == 0).all((-1, -2))
            v = get(7885)["vote"][n - 7883][empty]
            np.testing.assert_array_equal(v[:, 5], v[:, 8])
            np.testing.assert_array_equal(r["gate"][..., 0, :], r["gate"][..., 1, :])

    def test_refresh(self):
        ref = get(7892)
        audit = get(7895)
        g = audit["groups"]
        same(g[:, :, :, 0, :, 1], ref["groups"][..., 2])
        same(g[:, :, :2, 0, :, 2], get(7886)["groups"][:, :, 1:3])
        same(g[..., 2], np.broadcast_to(g[:, :, :, :1, :, 2], g[..., 2].shape))
        same(g[..., 2].mean((2, 3)), 0.21 + 0.58 * get(7886)["groups"][:, :, 0])
        for y, x in [(ref, ref["groups"].mean(2)), (audit, g.mean((2, 3)))]:
            for n, start in ((5, ""), (0, "aug_")):
                z = x[:, :, n]
                if y is ref:
                    confirm(z[..., :1] - z[..., [1, 5]], y[start + "adjusted"])
                    confirm(z[..., :1] - z[..., [2, 3]], y[start + "againstChoice"])
                else:
                    confirm(z[..., :1] - z[..., [1, 2]], y[start + "adjusted"])
                    confirm(z[..., 4:5] - z[..., [0, 3]], y[start + "againstOrder"])
                confirm(
                    z[..., :1] - x[:, :, [8, 3, 6, 13, 14, 15, 16], 0],
                    y[start + "againstDirect"],
                )

    def test_shift(self):
        y = get(7898)
        g = y["groups"]
        same(g[:, :, 0][..., [1, 4, 5]], get(7895)["groups"][..., [4, 0, 2]])
        same(g[:, :, 0, ..., 2], g[:, :, 1, ..., 2])
        for n, start in ((5, ""), (0, "aug_")):
            z = g[..., n, :].mean((2, 3, 4))
            confirm(z[..., :1] - z[..., [1, 2]], y[start + "adjusted"])
            confirm(z[..., :1] - z[..., 3:4], y[start + "againstAverage"])
