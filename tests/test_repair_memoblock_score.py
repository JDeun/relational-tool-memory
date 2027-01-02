import unittest

import numpy as np
import rtm_repair_memoblock_score as s
import rtm_repair_memoblock_verify as independent
from rtm_repair_memoblock_verify import verify
from test_repair_memoblock_policy import sample


class TestProtection(unittest.TestCase):
    def test_recount(self):
        d, raw, z, ref = sample()
        y = s.evaluate(z, raw)
        verify(d, raw, z, y)
        independent.tools(d, raw, z, y)
        np.testing.assert_allclose(
            y["expected"][:, 0], s.fit.evaluate(ref)["expected"][..., [0, 12]]
        )
        np.testing.assert_array_equal(y["admitted"][0], [[24, 24], [3, 7], [1, 1]])

    def test_invalid(self):
        _, raw, z, _ = sample()
        raw[1]["stressNativeError"][2] = 0.004
        with self.assertRaises(ValueError):
            s.evaluate(z, raw)

    def test_zero(self):
        _, _raw, z, _ = sample()
        z["choices"].fill(0)
        np.testing.assert_array_equal(s.tool_scores(z), 0.5)
