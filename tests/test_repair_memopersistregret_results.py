"""Cross-round comparisons with independently enumerated inference."""

import unittest

import numpy as np
from test_repair_memofield_results import confirm, get


def same(x, y):
    np.testing.assert_allclose(x, y, atol=1e-12, rtol=0)


class History(unittest.TestCase):
    def test_decay(self):
        y = get(7925)
        for i, prefix in ((3, ""), (0, "mask_")):
            g = y["groups"][..., i, :].mean((2, 3))
            delta = g[..., :1] - g[..., 1:]
            confirm(delta, y[prefix + "adjusted"])
            same(y[prefix + "gain"], delta.mean(1))
        b = get(7924)
        r = get(7912)
        # Three stable rates overlap the older four-rate study.
        for i, j in ((0, 0), (1, 1), (4, 3)):
            same(b["action"][:, 6 * i, 1], r["action"][0, :, j, 2])
            same(b["action"][:, 6 * i, 2], r["action"][0, :, j, 1])

    def test_history(self):
        a, b, c = get(7925), get(7928), get(7937)
        same(a["summary"][:, 3, 1:3], b["summary"][:, 0, 3:])
        same(a["byHistory"][:, 0, 3, 1:3], b["summary"][:, 2, 3:])
        same(a["calls"].mean((0, 1))[1:3], b["calls"][0, 3:])
        same(a["historyCalls"][0, 1:3], b["calls"][2, 3:])
        same(b["summary"][:, :, 0], np.broadcast_to(b["summary"][:, :1, 0], (2, 3)))
        for name in ("loss", "calls", "excess", "groups", "summary"):
            same(b[name][..., :3], c[name][..., :3])
        same(b["value"], b["loss"][:, 0] - np.diag(b["loss"][:, :3]))
        same(b["loss"][1], b["loss"][[0, 2]].mean(0))

    def test_regret(self):
        x, y, z = get(7936), get(7937), get(7938)
        same(x["weights"].sum(-1), 1)
        ask = x["weights"][:, :, 0]
        self.assertEqual(((ask > 0) & (ask < 1)).sum(), 1)
        same(y["excess"][[0, 2], -1], z["lower"])
        same(y["worst"][-1], z["upper"])
        same(z["lower"], z["upper"])
        self.assertLess(y["worst"][-1], y["worst"][:-1].min())
        self.assertTrue((y["excess"][1] <= y["excess"][[0, 2]].mean(0) + 1e-12).all())
