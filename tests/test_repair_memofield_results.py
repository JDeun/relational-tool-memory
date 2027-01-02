"""Cross-experiment controls and independent family-level inference R7808–7820."""

import unittest

import numpy as np
from test_repair_memoeditmap_results import get, validate


def confirm(delta, reported):
    # Enumerate the absolute signed sums by two groups of eight. This
    # allows non-dyadic integrated probabilities, using the registered tolerance.
    def signs(row):
        v = np.zeros(1)
        for x in row:
            v = np.concatenate([v - x, v + x])
        return v

    raw = []
    for row in delta.transpose(0, 2, 1).reshape(-1, 16):
        dist = signs(row[:8])[:, None] + signs(row[8:])
        raw.append((abs(dist) >= abs(row.sum()) - 1e-12).mean())
    p = np.array(raw)
    adj = [min(1, max(x * sum(p >= x) for x in p if x <= val)) for val in p]
    np.testing.assert_array_equal(np.asarray(adj).reshape(reported.shape), reported)


class Controls(unittest.TestCase):
    def test_display(self):
        y = get(7808)
        x = y["groups"]
        validate(x[..., :1] - x[..., 1:3], y["adjusted"])
        validate(x[..., :1] - x[..., 3:9], y["againstDirect"])
        m = get(7810)
        self.assertEqual((m["output"] == 0).sum(), 55)
        self.assertEqual((m["output"][:, 0] == m["output"][:, 1]).sum(), 14)

    def test_execution(self):
        y = get(7811)
        x = y["groups"][:, :, 1]
        validate((x[:, :, 0, 2] - x[:, :, 0, 1])[..., [0, 2]], y["adjusted"])
        diff = (x[:, :, :1, 2] - x[:, :, 1:, 2])[..., [0, 2]]
        validate(diff.reshape(2, 16, 4), y["againstDirect"])

    def test_equivalences(self):
        a, b, c = get(7814)["groups"], get(7817)["groups"], get(7820)["groups"]

        def same(x, y):
            np.testing.assert_allclose(x, y, atol=1e-12, rtol=0)

        same(a[..., 0, :], b[..., 4, :])
        same(a[..., 0, :], c[0, ..., 1, :])
        same(a[..., 1, :], b[..., 2, :])
        for g in c:
            same(a[..., 1, :], g[..., 3, :])
        for idx in [2, 3, 6, 7]:
            same(c[0, ..., idx, :], c[1, ..., idx, :])
        original = get(7811)["groups"][:, :, :2]
        for j, q in enumerate((0.55, 0.65, 0.75, 0.85, 0.95)):
            same(a[:, :, :, j, :, 2, :4], original[..., 0, :])
            same(a[:, :, :, j, :, 1, 0], original[..., 2, 0] - (1 - q) / 2)

    def test_audit_rules(self):
        for n in [7814, 7817]:
            y = get(n)
            x = y["groups"].mean((2, 3))
            confirm((x[:, :, 0, 0] - x[:, :, 0, 1])[..., [0, 2]], y["adjusted"])
            if n == 7814:
                confirm(
                    (x[:, :, 0, 3] - x[:, :, 0, 1])[..., [0, 2]], y["knownAdjusted"]
                )
                alt = (x[:, :, :1, 0] - x[:, :, 1:, 0])[..., [0, 2]]
                confirm(alt.reshape(2, 16, 4), y["againstDirect"])
        y = get(7820)
        x = y["groups"].mean((3, 4))[:, :, :, 0]
        confirm((x[1, :, :, 0] - x[1, :, :, 1])[..., [0, 2]], y["adjusted"])
        combined = x.mean(0)[..., 2]
        confirm(combined[..., :1] - combined[..., 5:7], y["againstSingle"])
