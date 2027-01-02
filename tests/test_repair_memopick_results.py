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

    def test_conservative(self):
        prior = get(7852)["older"]
        new = get(7855)["older"]
        self.assertTrue((new[..., 0] <= prior[..., :2].min(-1) + 1e-12).all())
        y = get(7856)
        g = y["groups"]
        np.testing.assert_array_equal(g[..., 4:7], get(7853)["groups"][..., [0, 1, 4]])
        r = g.mean((0, 3))
        avg = r.mean(2)
        confirm(
            np.stack(
                (
                    r[..., 4, 0] - r[..., 4, 4],
                    avg[..., 0] - avg[..., 6],
                    avg[..., 0] - avg[..., 5],
                ),
                -1,
            ),
            y["adjusted"],
        )
        confirm(avg[..., :1] - avg[..., 7:9], y["againstDirect"])
        np.testing.assert_allclose(g[0, ..., 1], g[1, ..., 1], rtol=0, atol=1e-12)

    def test_rebuild_with_informative_history(self):
        # Descriptive follow-up. Only score changes where correcting the
        # version actually changes the earlier reply. Assume a valid check.
        d = get(7840)
        self.assertEqual(len(np.unique(d["testText"])), 704)
        self.assertEqual(len(np.unique(d["trainText"])), 896)
        mask = d["runs"][:, 0, 1] != d["runs"][:, 0, 2]
        votes = get(7843)["vote"][..., 0][:, mask]
        self.assertEqual(votes.shape, (2, 32, 2, 2, 2))

        def points(error):
            return np.stack(
                [(1 + (-1) ** t * votes[:, :, :, t ^ error, t]) / 2 for t in range(2)],
                -1,
            ).reshape(2, 128)

        before, after = points(1), points(0)
        np.testing.assert_array_equal(before.sum(1), [107, 103])
        np.testing.assert_array_equal(after.sum(1), [104, 104])
        np.testing.assert_array_equal((before < after).sum(1), [3, 9])
        np.testing.assert_array_equal((before > after).sum(1), [6, 8])
