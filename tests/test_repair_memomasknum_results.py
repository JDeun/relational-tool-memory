"""Cross-check corrected ledgers, paired interventions and family tests R7900–7914."""

import unittest

import numpy as np
from rtm_repair_memomasknum_policy import METHODS
from test_repair_memofield_results import confirm, get


def same(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-12)


DIRECT = [4, 5, 6, 7, 14, 8, 9, 10, 11, 15, 12, 16, 17, 18]


class Results(unittest.TestCase):
    def test_primary(self):
        y = get(7904)
        g = y["groups"]
        c = g[:, :, 0]
        r = y["corrections"]
        net = r[..., 1] - r[..., 0]
        same(net, r[..., 2] - r[..., 3])
        same(c, 0.5 + 0.375 * net.sum(2))
        same(g.mean(2), 0.15 + 0.70 * c)
        confirm(c[:, :, :1] - c[:, :, 1:4], y["adjusted"])
        confirm(c[:, :, :1] - c[:, :, DIRECT], y["againstDirect"])
        self.assertEqual(len(METHODS), 19)
        self.assertEqual(len(set(DIRECT)), 14)
        same(y["repairGain"], (net[..., 0] - net[..., 3]).mean(1))
        for n in (7901, 7902):
            r = get(n)
            np.testing.assert_array_equal(r["params"], get(n - 18)["params"])
            np.testing.assert_array_equal(r["control"][:, :, 0], 0)
            self.assertEqual(r["control"].shape, (2, 120, 4))
            self.assertEqual(len(set(r["controlRows"])), 120)
            self.assertTrue((r["controlRows"] % 2 == 0).all())
        data = get(7900)
        for n in (7804, 7822, 7840, 7858, 7882):
            self.assertTrue(
                set(data["runs"][..., 0].flat).isdisjoint(get(n)["runs"][..., 0].flat)
            )

    def test_direct(self):
        v = get(7903)["vote"]
        # Shared small models and ridge/simple controls, independent of backbone.
        for index in (6, 10, 14, 15, 16, 17, 18):
            np.testing.assert_array_equal(v[0, ..., index], v[1, ..., index])
        same(get(7903)["coef"], get(7885)["coef"])
        same(get(7903)["oldCoef"], get(7885)["oldCoef"])

    def test_order(self):
        y = get(7907)
        g = y["groups"]
        same(g[:, :, :2, 0, :, 2], get(7904)["groups"][:, :, 1:3])
        same(g[:, :, :, 0, :, 6], g[:, :, :, 3, :, 6])
        same(g[:, :, 4, :, :, 2], g[:, :, 4, :, :, 6])
        avg = g.mean((2, 3))
        for j, prefix in ((3, ""), (0, "mask_")):
            a = avg[:, :, j]
            confirm(a[..., 4:5] - a[..., [6, 5]], y[prefix + "adjusted"])
            confirm(a[..., 4:5] - a[..., [0, 3]], y[prefix + "againstOrder"])
            confirm(a[..., 4:5] - avg[:, :, DIRECT, 4], y[prefix + "againstDirect"])

    def test_skip(self):
        y = get(7910)
        same(y["groups"][..., 1:], get(7907)["groups"][..., :5])
        self.assertTrue((y["calls"][:, :, 0] <= y["calls"][:, :, 1] + 1e-12).all())
        avg = y["groups"].mean((2, 3))
        for j, prefix in ((3, ""), (0, "mask_")):
            a = avg[:, :, j]
            confirm(a[..., :1] - a[..., 1:4], y[prefix + "adjusted"])
            confirm(a[..., :1] - avg[:, :, DIRECT, 0], y[prefix + "againstDirect"])

    def test_shift(self):
        y = get(7913)
        g = y["groups"]
        same(g[:, :, 0, ..., 1], get(7910)["groups"][..., 0])
        same(g[:, :, 0, ..., 2], g[:, :, 1, ..., 2])
        same(g[:, :, 0, ..., 4], get(7910)["groups"][..., 3])
        same(g[:, :, 1, ..., 5], get(7910)["groups"][..., 2])
        for j, prefix in ((3, ""), (0, "mask_")):
            a = g[..., j, :].mean((3, 4))
            confirm(a[:, :, 1, 2:3] - a[:, :, 1, 1:2], y[prefix + "adjusted"])
            avg = a.mean(2)
            confirm(avg[..., :1] - avg[..., 1:4], y[prefix + "againstSimple"])

    def test_fixed_choice_limits(self):
        b = get(7916)
        u = b["ceiling"]
        for n in [7907, 7910, 7913]:
            y = get(n)["groups"]
            for j, controls in enumerate([(4, 5), (8, 9)]):
                for k, index in enumerate(controls):
                    diff = y[..., j, :] - y[..., index, :]
                    self.assertTrue(
                        (diff.mean(1).reshape(2, -1) <= u[:, j, k, None] + 1e-12).all()
                    )
        active = (np.abs(get(7915)["gap"]) > 0).reshape(2, 16, -1, 2, 2).any(2)
        for i in range(2):
            for j in range(3):
                for k in range(2):
                    mask = active[i, :, :, k].any(-1) if j == 2 else active[i, :, j, k]
                    # The extremal vector makes every active contribution positive.
                    signs = 1 - 2 * ((np.arange(2**16)[:, None] >> np.arange(16)) & 1)
                    self.assertEqual(
                        (abs(signs @ mask) >= mask.sum()).mean(), b["floor"][i, j, k]
                    )
