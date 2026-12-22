"""Cross-check family-level inferences and shared conditions for R7844–7853."""

import unittest

import numpy as np
from test_repair_memofield_results import confirm, get


class Comparisons(unittest.TestCase):
    def test_fitted(self):
        x = get(7844)
        families = x["groups"].mean(2)
        confirm(families[:, :, :1] - families[:, :, 4:5], x["adjusted"][:, None])
        confirm(
            families[:, :, :1] - families[:, :, [1, 2, 3, 8, 9, 10]], x["againstDirect"]
        )
        g = get(7847)["groups"][..., 1]
        np.testing.assert_allclose(g.mean(2), x["groups"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            g[:, :, 0].mean(1), x["ambiguous"], rtol=0, atol=1e-12
        )

    def test_interventions(self):
        y = get(7847)
        info = y["informative"][None, :, 0]
        confirm(info[..., :1] - info[..., [1, 5]], y["infoAdjusted"][None, :])
        g = y["groups"][:, :, 0].mean(2)
        confirm(g[:, :, 0, :1] - g[:, :, 0, [1, 5]], y["adjusted"])
        confirm(g[:, :, :1, 0] - g[:, :, [1, 2, 3, 8, 9, 10], 0], y["againstDirect"])
        np.testing.assert_allclose(
            y["groups"][..., 1], y["groups"][..., 3:5].mean(-1), atol=1e-12, rtol=0
        )

    def test_channels(self):
        z = get(7850)
        g = z["groups"]
        w = z["weights"]
        confirm((w[:, :, 0, :2] - w[:, :, 1, :2]) * [1, -1], z["shiftAdjusted"])
        confirm(g[:, :, 1, :1] - g[:, :, 1, 6:8], z["adjusted"])
        np.testing.assert_allclose(
            g[..., :11].mean(2),
            get(7847)["groups"][:, :, 0, 0, :, 1],
            atol=1e-12,
            rtol=0,
        )
        np.testing.assert_allclose(g[:, :, 0], 0.5, atol=1e-12, rtol=0)
        np.testing.assert_allclose(w.sum(-1), 1, atol=1e-12, rtol=0)

    def test_override(self):
        y = get(7853)
        g = y["groups"].mean((0, 3, 4))
        confirm(g[:, :, :1] - g[:, :, [4, 1, 2]], y["adjusted"])
        confirm(g[:, :, :1] - g[:, :, 7:9], y["againstDirect"])
        np.testing.assert_allclose(
            y["groups"][0, ..., 2:7], y["groups"][1, ..., 2:7], atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(
            y["groups"][:, 0, ..., 8], y["groups"][:, 1, ..., 8], atol=1e-12, rtol=0
        )
        votes = get(7843)["vote"]
        for new_rate, idx in ((0.55, 0), (0.95, 4)):
            for drift, k in ((0, 0), (0.25, 1)):
                a = y["groups"][0, :, :, k, idx, 4:7]
                out = 0
                for t, h, b in np.ndindex(2, 2, 2):
                    p = (1 - drift if h == t else drift) * (
                        new_rate if b == t else 1 - new_rate
                    )
                    v = votes[:, :, :, h, b][..., [0, 5, 6]]
                    out += p * (1 + (-1) ** t * v) / 4
                np.testing.assert_allclose(
                    a, out.reshape(2, 16, 4, 2, 3).mean((2, 3)), atol=1e-12, rtol=0
                )
