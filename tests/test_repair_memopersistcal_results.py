"""Cross-panel checks for audit-based profile calibration."""

import unittest

import numpy as np
from test_repair_memofield_results import confirm, get
from test_repair_memopersistregret_results import same


class Calibration(unittest.TestCase):
    def test_transfer(self):
        d, z = get(7921), get(7933)
        x, y = get(7939), get(7940)
        base = get(7934)
        np.testing.assert_array_equal(x["rates"], z["rates"])
        np.testing.assert_array_equal(d["rates"], z["rates"])
        same(x["choice"].sum(-1), 1)
        same(x["mix"].sum(-1), 1)
        for i in (4, 7):
            same(x["choice"][..., i, 1], 1)
            same(base["groups"][..., i], y["groups"][..., i])
        same(y["groups"][..., 9:], base["groups"][..., [0, 9]])
        same(y["preserved"], base["preserved"])
        same(y["groups"].mean((1, 2)), y["summary"])
        same(
            (x["accuracy"] * d["mix"][None, :, None, :]).sum(-1),
            get(7922)["overall"][:, :, :9],
        )

    def test_inference(self):
        y = get(7940)
        a = y["groups"].mean(2)
        for ids, key, delta in (
            ([9, 10], "adjusted", "gain"),
            ([1, 2, 3, 5, 6, 7, 8], "againstDirect", "lead"),
        ):
            diff = a[..., :1] - a[..., ids]
            confirm(diff, y[key])
            same(diff.mean(1), y[delta])
        same(y["guard"].mean(1), y["gain"][:, 0])
        same(
            y["keep"],
            (y["gain"] >= 0.005 - 1e-12).all(1)
            & (y["adjusted"] <= 0.05).all(1)
            & (y["guard"] >= -0.01 - 1e-12).all(1)
            & y["preserved"],
        )
        same(
            y["directPass"],
            (y["lead"] >= 0.02 - 1e-12).all(1)
            & (y["againstDirect"] <= 0.05).all(1)
            & y["preserved"],
        )
