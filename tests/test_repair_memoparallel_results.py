"""Frozen contrasts and audit diagnostics, without pooling panels."""

import unittest

import numpy as np
from test_repair_memofield_results import confirm, get
from test_repair_memopersistregret_results import same


def validate(case, n):
    x = get(n - 1)
    y = get(n)
    g = y["groups"].mean(2)
    for key, indices in (
        ("adjusted", [9, 4]),
        ("againstDirect", [1, 2, 3, 5, 6, 7, 8]),
    ):
        d = g[..., :1] - g[..., indices]
        confirm(d, y[key])
        same(d.mean(1), y["gain" if key == "adjusted" else "lead"])
    same(g.mean(1), y["summary"])
    same(y["groups"].mean(1), y["overall"])
    a = (y["adjusted"] <= 0.05).all(1) & (y["gain"] >= 0.01 - 1e-12).all(1)
    b = (y["againstDirect"] <= 0.05).all(1) & (y["lead"] >= 0.02 - 1e-12).all(1)
    same(b, y["directPass"])
    same(a & y["preserved"], y["keep"])
    same(y["keep"] & b, y["superior"])
    for j in range(2):
        raw = get(n - 3 + j)
        case.assertEqual(len(set(raw["controlRows"])), 120)
        case.assertTrue((raw["controlRows"] % 2 == 0).all())
        same(raw["control"][..., 0], 0)
        np.testing.assert_allclose(raw["gate"].sum(-1), 1, rtol=0, atol=2e-6)
        for path in (4, 7):
            v = x["vote"][j, ..., path]
            same(v[0], v[1])
            same(v[2], v[1])
    # Two pairs are mirror images. There is no chronological advantage
    # in the marginal test distribution.
    same(x["mix"][[0, 2]], x["mix"][[1, 3], ::-1])
    same(x["mix"][4], x["mix"][4, ::-1])


class Trust(unittest.TestCase):
    def test_development(self):
        validate(self, 7922)
        a, b = get(7900), get(7918)
        for k in ("runs", "groups", "names", "testText", "general"):
            np.testing.assert_array_equal(a[k], b[k])
        same(a["testKey"][..., :19], b["testKey"])

    def test_confirmation(self):
        validate(self, 7934)
        a, b = get(7918), get(7930)
        self.assertFalse(set(a["testText"].flat) & set(b["testText"].flat))
        self.assertFalse(set(a["runs"][..., 0].flat) & set(b["runs"][..., 0].flat))
        for k in ("trainTrust", "trainMass", "trainKey", "profiles", "general"):
            np.testing.assert_array_equal(a[k], b[k])
        for k in ("mix", "rates", "coef"):
            np.testing.assert_array_equal(get(7921)[k], get(7933)[k])
        for n in (7931, 7932):
            x, y = get(n - 12), get(n)
            self.assertTrue("loss" in x and "loss" not in y)
            self.assertFalse("trainTime" in y)
            names = [k for k in x if "_" in k]
            self.assertGreater(len(names), 8)
            for k in names:
                np.testing.assert_array_equal(x[k], y[k])
