import unittest

import numpy as np
import rtm_repair_memotransfercheck_data as d


class FixedRules(unittest.TestCase):
    def test_constant(self):
        key = np.zeros((64, 2, 2, 2, 2, 3, 19))
        m = np.zeros((2, 3, 64, 2, 2, 2, 17))
        x = {"profiles": d.TRUST, "testKey": key}

        def fit():
            return d.fit_allocators(
                x, {"coef": np.zeros(171), "vote": np.sign(m), "margins": m}
            )

        np.testing.assert_array_equal(fit(), 0)
        m[0, ..., 0] = 1 - 2 * np.arange(2)[:, None]
        m[0, ..., 14:16] = m[0, ..., :1]
        r = fit()
        np.testing.assert_array_equal(r[1:], 0)
        np.testing.assert_allclose(
            r[0, :, 0] + r[0, :, 1:3].sum(1) * (1 + 12 * 0.21) / 14, 0.21, atol=1e-12
        )

    def test_repeated_fields(self):
        with self.assertRaisesRegex(ValueError, "16 separate"):
            d.build([], ["field"] * 16, [], {})
