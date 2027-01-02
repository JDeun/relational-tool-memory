import unittest

import numpy as np
import rtm_rounding_limit as s


class TestLimit(unittest.TestCase):
    def test_prior_and_full_enumeration(self):
        paths, kind, prior = s.catalogue()
        self.assertEqual(paths.shape, (49, 33))
        self.assertEqual(len(np.unique(paths, axis=0)), 49)
        np.testing.assert_array_equal(np.bincount(kind), [3, 30, 2, 14])
        np.testing.assert_allclose(np.bincount(kind, weights=prior), np.full(4, 0.25))
        x = s.data.blind()[:9]
        p, _ = s.posteriors(x)
        for row, estimate in zip(x, p, strict=True):
            likelihood = np.prod(
                np.where(row[:, 8], paths[:, :32], 1 - paths[:, :32]), axis=1
            )
            self.assertAlmostEqual(
                estimate, np.average(paths[:, 32], weights=prior * likelihood)
            )

    def test_family_mask_and_relabeling(self):
        x = s.data.blind()[::128]
        kinds = np.arange(len(x)) % 4
        p, w = s.posteriors(x, kinds)
        self.assertTrue((w[kinds[:, None] != s.catalogue()[1]] == 0).all())
        codes = s.data.signatures()
        y = x.copy()
        for j in (0, 4):
            old = x[:, :, None, j : j + 4]
            index = (old == codes).all(-1).argmax(-1)
            y[:, :, j : j + 4] = codes[(index + 3) % 8]
        np.testing.assert_array_equal(s.posteriors(y, kinds)[0], p)
        y[0, 0, 8] ^= 1
        with self.assertRaises(ValueError):
            s.posteriors(y, kinds)
