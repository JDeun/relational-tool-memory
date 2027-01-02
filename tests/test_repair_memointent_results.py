"""Post-score checks of family tests and decision costs, R7790 through R7802."""

import unittest

import numpy as np
from test_repair_memoeditmap_results import get, validate


class Outcomes(unittest.TestCase):
    def test_intent(self):
        for n, baseline, end in [(7790, 1, 9), (7793, 4, 3)]:
            d = get(n)
            a = d["groups"]
            validate(a[..., :1] - a[..., baseline : baseline + 1], d["adjusted"])
            validate(
                a[..., :1] - a[..., 2 if n == 7790 else 1 : end], d["againstDirect"]
            )
        v = get(7789)["vote"]
        np.testing.assert_array_equal((v[..., 0] != v[..., 1]).sum((1, 2, 3)), [2, 0])

    def test_actions(self):
        for n in (7796, 7799, 7802):
            d = get(n)
            g = d["groups"]
            if n == 7802:
                # Clear the denominator contributed by twentieths and ten
                # equally weighted conditions. Round only machine-level noise.
                x = g.mean((2, 3)) * 100
                a = np.rint(x * 2**24) / 2**24
                np.testing.assert_allclose(a, x, rtol=0, atol=1e-12)
                new, old, measures = 0, 1, [0, 2]
            else:
                a = g[:, :, 1]
                new, old, measures = (2, 1, [0, 2]) if n == 7796 else (2, 0, [2])
            change = a[:, :, 0, new, 0] - a[:, :, 0, old, 0]
            validate(change[..., measures], d["adjusted"])
            rival = a[:, :, :1, new, 0, 2:4] - a[:, :, 1:3, new, 1, 2:4]
            validate(rival.reshape(2, 16, 4), d["againstDirect"])

    def test_noisy_decomposition(self):
        g = get(7802)["groups"]
        original = get(7796)["groups"]
        for i, quality in enumerate((0.55, 0.65, 0.75, 0.85, 0.95)):
            np.testing.assert_allclose(
                g[:, :, :, i, :, 2, :, :4],
                original[:, :, :2, :3, 0],
                rtol=0,
                atol=1e-12,
            )
            # Replacing the checked side with an independent report preserves
            # the other side's law in every family and every router.
            ideal = original[:, :, :2, :3, 2, :, 0]
            np.testing.assert_allclose(
                g[:, :, :, i, :, 1, :, 0], ideal - (1 - quality) / 2, rtol=0, atol=1e-12
            )
        np.testing.assert_array_equal(g[:, :, 1, 2:, :, 0], g[:, :, 1, 2:, :, 1])
