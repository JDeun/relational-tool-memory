import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_validity_input as source
import rtm_carry_online_budget_confirmation_validity_read as m


class ValidityRead(unittest.TestCase):
    def test_fixed_read_inputs(self):
        a, b = [m.Validity(k) for k in m.RUN]
        x, w, weights, legacy, check = a.inputs(source.DEST)
        v, u, hashes, old, reference = b.inputs(source.DEST)
        self.assertNotEqual(a.tag, b.tag)
        for left, right in (
            (x, v),
            (w, u),
            (legacy, old),
            (check, reference),
            (hashes, weights),
        ):
            np.testing.assert_array_equal(left, right)
        self.assertEqual(legacy.shape, (48, 2, 8))
        self.assertEqual(check.shape, (5, 48, 4))
        self.assertFalse(np.array_equal(a.scales, b.scales))

    def test_row_permutation_preserves_bayes(self):
        x, *_ = m.Validity("qwen").inputs(source.DEST)
        with np.load(source.DEST) as f:
            for seq in x.numpy():
                np.testing.assert_allclose(
                    source.actual(seq), f["target"].ravel(), rtol=0, atol=1e-12
                )
