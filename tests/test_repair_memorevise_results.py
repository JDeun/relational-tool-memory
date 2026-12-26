"""Cross-run paired inference and correction identity checks, R7858–R7875."""

import unittest

import numpy as np
from test_repair_memofield_results import confirm, get


class Results(unittest.TestCase):
    def test_ranking(self):
        y = get(7862)
        g = y["groups"].mean(2)
        confirm(g[:, :, :1] - g[:, :, [1, 5]], y["adjusted"])
        self.controls(g, y)
        c = y["corrections"]
        delta = c[..., 2] - c[..., 3]
        np.testing.assert_allclose(delta, c[..., 1] - c[..., 0], rtol=0, atol=1e-12)
        confirm(
            np.concatenate((delta[..., 0], delta[..., 0] - delta[..., 1]), -1),
            y["againstRepair"],
        )
        np.testing.assert_allclose(
            y["groups"][:, :, 0], 0.5 + 0.375 * delta.sum(2), atol=1e-12, rtol=0
        )

    def controls(self, g, y):
        confirm(g[:, :, :1] - g[:, :, [2, 3, 4, 6, 7, 12, 13, 14]], y["againstDirect"])

    def test_sources(self):
        y = get(7865)
        g = y["groups"]
        np.testing.assert_allclose(
            g[:, :, :2, :, 1], get(7862)["groups"][:, :, 1:3], atol=1e-12, rtol=0
        )
        agg = g.mean(2)
        delta = g[..., 0, 0] - g[..., 0, 1]
        confirm(
            np.stack(
                [
                    delta.mean(2),
                    agg[:, :, 0, 0] - agg[:, :, 0, 3],
                    delta[:, :, [1, 3]].mean(2),
                ],
                -1,
            ),
            y["adjusted"],
        )
        self.controls(agg[..., 0], y)

    def test_refresh(self):
        y = get(7868)
        np.testing.assert_allclose(
            y["groups"][..., 7], get(7865)["groups"][..., 1], atol=1e-12, rtol=0
        )
        changed = y["changed"].mean(1)[None]
        confirm(changed[..., :1] - changed[..., [1, 3]], y["infoAdjusted"][None, :])
        g = y["groups"].mean(2)
        confirm(g[:, :, 0, :1] - g[:, :, 0, [3, 1, 2]], y["adjusted"])
        self.controls(g[..., 0], y)
        v = get(7867)
        # 3/4 of records distinguish, and with random refresh exactly one
        # of the two sources has its observed version replaced.
        expected = v["rates"].mean(1) * 0.75
        np.testing.assert_allclose(
            y["changed"][:, :, 3].mean(0), expected, rtol=0, atol=1e-12
        )

    def test_guarantee(self):
        x, y = get(7870), get(7871)
        self.assertEqual(x["threshold"], 3)
        self.assertGreater(x["lower"][1], 0.01)
        self.assertLess(x["upper"][2], 0.00703)
        g = y["groups"]
        np.testing.assert_allclose(
            g[..., [1, 2, 5]], get(7865)["groups"][..., [1, 0, 5]], rtol=0, atol=1e-12
        )
        impact = g[..., 0, 0] - g[..., 0, 1]
        confirm(
            np.stack([impact.mean(2), impact[:, :, [1, 3]].mean(2)], -1), y["adjusted"]
        )
        self.controls(g.mean(2)[..., 0], y)

    def test_masks(self):
        y = get(7874)
        g = y["groups"]
        np.testing.assert_allclose(g[..., :15], get(7862)["groups"], rtol=0, atol=1e-12)
        mean = g.mean(2)
        confirm(mean[:, :, :1] - mean[:, :, [10, 11]], y["adjusted"])
        confirm(mean[:, :, :1] - mean[:, :, [15, 4]], y["againstSum"])
        self.assertTrue((y["flips"] >= 0).all())

    def test_time_of_refresh(self):
        y = get(7877)
        g = y["groups"]
        np.testing.assert_allclose(
            g[..., 1], get(7868)["groups"][..., 0], rtol=0, atol=1e-12
        )
        avg = g.mean(2)
        confirm(avg[:, :, 5, :1] - avg[:, :, 5, [1, 5]], y["adjusted"])
        confirm(avg[:, :, 5, :1] - avg[:, :, 5, [2, 3]], y["againstChoice"])
        confirm(
            avg[:, :, 5:6, 0] - avg[:, :, [3, 6, 7, 12, 13, 14], 0], y["againstDirect"]
        )
        np.testing.assert_allclose(y["swapRate"][..., 5], 0.5, rtol=0, atol=1e-12)
        np.testing.assert_allclose(g[..., 14, 0], g[..., 14, 1], rtol=0, atol=1e-12)

    def test_balanced_environment_identities(self):
        x, y = get(7862), get(7871)
        c, d = y["clean"], y["wrong"]
        r = x["corrections"]
        gain = r[..., 1] - r[..., 0]
        np.testing.assert_allclose(c - d, 0.75 * gain[:, :, 0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(c + d - 1, 0.75 * gain[:, :, 1], rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            x["groups"].mean(2), 0.15 + 0.70 * c, rtol=0, atol=1e-12
        )
        for k in (1, 2, 3):
            np.testing.assert_allclose(
                get(7865)["groups"][..., k].mean(2), 0.21 + 0.58 * c, rtol=0, atol=1e-12
            )

    def test_numeric_collisions(self):
        d = get(7858)
        history = set(map(tuple, d["trainKey"].reshape(-1, 57)))
        panel = list(map(tuple, d["testKey"].reshape(-1, 57)))
        self.assertEqual(len(history.intersection(panel)), 37)
        self.assertEqual(sum(f in history for f in panel), 236)
        y = get(7880)
        np.testing.assert_allclose(
            y["points"][:, 0] / 512, get(7862)["overall"][:, 0], rtol=0, atol=1e-12
        )
        for a, b in [(1, 2), (3, 4)]:
            np.testing.assert_array_equal(
                y["points"][:, a] + y["points"][:, b], y["points"][:, 0]
            )
            self.assertEqual(y["ceiling"][a] + y["ceiling"][b], y["ceiling"][0])

    def test_zero_signal(self):
        panel = get(7858)
        zero = (panel["testKey"] == 0).all((-1, -2))
        clean = zero.reshape(64, 2, 4, 2)[:, :, [0, 3]].reshape(-1)
        self.assertEqual(clean.sum(), 36)
        votes = get(7879)["vote"][:, clean]
        y = np.tile([1, -1, -1, 1], 128)[clean]
        for j, n in enumerate((7859, 7860)):
            r = get(n)
            np.testing.assert_array_equal(r["writeNorm"][zero.ravel()], 0)
            np.testing.assert_allclose(
                r["live"][zero], r["logits"][zero][:, 7], atol=0.003, rtol=0
            )
            for k in [0, 5]:
                np.testing.assert_array_equal(votes[j, :, k], votes[j, :, 7])
                self.assertEqual((votes[j, :, k] * y == 1).sum(), [18, 8][j])
