"""R7961–7962 fixed-budget controls and paired tests across 16 families."""

import unittest

import numpy as np
from test_repair_memofield_results import confirm, get
from test_repair_memopersistregret_results import same
from test_repair_memoseparate_results import counts


class Refresh(unittest.TestCase):
    def test_controls(self):
        y, fixed, z = get(7961), get(7955), get(7948)
        g = y["groups"]
        self.assertEqual(g.shape, (2, 16, 5, 4, 17, 6))
        same(g[..., 5], fixed["groups"][..., 5])
        original = get(7949)["groups"]
        for u in range(4):
            same(g[:, :, :, u, :, 5], original)
        # With the same four choices, disabled and always-neutral readers
        # ignore profile changes even on histories where a check is made.
        votes = z["vote"]
        for m in (7, 9):
            for t in (0, 2):
                same(votes[:, t, ..., m], votes[:, 1, ..., m])
            same(g[..., m, :4], fixed["groups"][..., m, :4])

    def test_budget(self):
        a = get(7960)
        i, j, k = np.indices((13, 13, 13))
        use = (i > k) | (j > k)
        np.testing.assert_array_equal(a["use"], use.reshape(169, 13))
        calls = get(7961)["calls"]
        same(calls, get(7955)["calls"])
        for r, (old, recent) in enumerate(get(7948)["rates"]):
            for u, error in enumerate((0, 0.10, 0.25, 0.45)):
                joint = counts(old)[i] * counts(recent)[j] * counts(error)[k]
                same(joint[use].sum(), calls[r, u])

    def test_contrasts(self):
        y, verified = get(7961), get(7962)
        self.assertEqual(y.keys(), verified.keys())
        for key in y:
            same(y[key], verified[key])

        g = y["groups"]
        avg = g.mean((2, 3))
        same(y["overall"], g.mean(1))
        same(y["byError"], g.mean((1, 2)))
        same(y["summary"], avg.mean(1))
        same(y["vsNone"], (avg[..., :5] - avg[..., 5:6]).mean(1))
        noisy = g[:, :, :, 3, 0]
        guard = (noisy[..., 0] - noisy[..., 5]).mean((1, 2))
        same(guard, y["guard"])

        primary = avg[..., 0, :1]
        fixed = get(7955)["groups"][..., 0, :1].mean((2, 3))
        methods = [avg[..., m, 0] for m in (1, 2, 6, 8)]
        direct = np.stack([*methods, avg[..., 8, 3]], -1)
        for key, other, adjusted, threshold, gate in (
            ("update", fixed, "againstFixed", 0.005, "refreshPass"),
            ("gain", avg[..., 0, 1:5], "adjusted", 0.005, "keep"),
            ("lead", direct, "againstDirect", 0.02, "directPass"),
        ):
            delta = primary - other
            confirm(delta, y[adjusted])
            same(delta.mean(1), y[key])
            passed = ((delta.mean(1) >= threshold - 1e-12) & (y[adjusted] <= 0.05)).all(
                1
            )
            if gate == "refreshPass":
                passed &= guard >= -0.01 - 1e-12
            same(y[gate], passed)
        same(y["superior"], y["refreshPass"] & y["keep"] & y["directPass"])
