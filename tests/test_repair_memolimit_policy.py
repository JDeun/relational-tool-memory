import unittest

import numpy as np
import rtm_repair_memolimit_policy as p
import rtm_repair_memopos_policy as prev
from test_repair_memopos_policy import sample


class CertificateTest(unittest.TestCase):
    def test_paired(self):
        d, r = sample()
        z = prev.policy(d, r)
        c = p.policy(d, r, z)
        self.assertTrue(c["certified"].any())
        a = c["choice"][c["certified"]]
        np.testing.assert_array_equal(a[:, 0], a[:, 1])
        z["paths"][0, 0, ..., 5] *= -1
        with self.assertRaises(ValueError):
            p.policy(d, r, z)

    def test_zero_and_opposite(self):
        x = np.zeros((13, 2, 1024, 2))
        x[4, :, ::2, 0] = 1
        x[4, :, 1::2, 0] = -1
        x[1] = x[4]
        x[1, :, 0, 0] = 0
        x[1, :, 2, 0] = -1
        x[1, :, 4, 0] = 1e-12
        a, b = p.compare_reads({"logits": x})
        self.assertEqual(int(b.sum()), 1018)
        self.assertTrue((a[..., 0] == 1).all())
