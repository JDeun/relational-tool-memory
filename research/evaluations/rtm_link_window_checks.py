"""Cross-check integrated one-record repairs with explicit single-record reads."""

import unittest

import numpy as np
import rtm_link_window as w


class WindowTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1183)
        self.u, self.v = rng.random((2, 16))
        self.z = rng.normal(size=16)
        self.code = {"x": (rng.integers(0, 2, 16), 1 + rng.random((2, 12)))}

    def test_unique(self):
        a, choice, _ = w.old.block(self.z, self.u, self.v, 0.4, self.code, None)
        b, sel, _, repeat = w.block(self.z, self.u, self.v, 0.4, self.code, True)
        self.assertEqual(repeat, 0)
        for name, v in b.items():
            np.testing.assert_allclose(v, a[name][:, 1:].mean(1), rtol=0, atol=1e-13)
        for name in choice:
            np.testing.assert_array_equal(sel[name], choice[name][1:])

    def test_duplicates(self):
        z = self.z.copy()
        z[1:4] = z[0]
        z[7] = z[8]
        b, sel, ref, repeat = w.block(z, self.u, self.v, 0.5, self.code, True)
        self.assertEqual(repeat, 6)
        result = {k: np.zeros((2, 16)) for k in sel}
        for r, observed in enumerate(z[w.swap.INDEX]):
            for pos in range(16):
                partner = np.flatnonzero(observed == z[pos])
                copy = observed.copy()
                if copy[pos] != z[pos]:
                    copy[pos] = z[pos]
                    if len(partner) == 1:
                        copy[partner[0]] = observed[pos]
                p = self.u + (self.v - self.u) / (1 + np.exp(-copy))
                if copy[pos] != observed[pos] and len(partner) == 1:
                    np.testing.assert_array_equal(p, ref[0])
                for k, a in sel.items():
                    result[k] += a[r, pos] * w.old.moments(p) / 120
        for k, expected in result.items():
            np.testing.assert_allclose(b[k], expected, atol=1e-13, rtol=0)
