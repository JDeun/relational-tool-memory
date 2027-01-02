import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memoprobe_policy as p


class BlindProbeTest(unittest.TestCase):
    def test_pick(self):
        phi = np.zeros((32, 3, 2, 3))
        phi[:, :, 0, 0] = phi[:, :, 1, 1] = 1
        phi[0, :2, 0] = [0, 0, 1]
        pick, margin = p.selection(phi)
        self.assertEqual(pick[0, 0, 1], 2)
        self.assertEqual(pick[0, 1, 0], 0)
        self.assertEqual(pick[0, 0, 0], 1)
        np.testing.assert_array_equal(margin[0, :, 0], 0)
        p2, margin2 = p.selection(phi[:, :, ::-1])
        np.testing.assert_array_equal(
            pick, p2[:, np.arange(8) ^ 1][:, :, np.arange(8) ^ 1]
        )
        np.testing.assert_array_equal(margin, -margin2[:, :, np.arange(8) ^ 1])

    def test_blind(self):
        def call(x):
            if x == 99:
                raise ValueError("Leaked target")
            return x * 2

        with patch.object(
            p.src, "factories", return_value=[(None, (call, call), (1,), (3,), (99,))]
        ):
            self.assertEqual(p.rerun()[0, 1, 2], "6")

    def test_indistinguishable(self):
        table = np.zeros((32, 2, 3))
        a = np.zeros((2, 32, 8, 8, 8, 5, 5), np.int8)
        x = np.zeros((32, 8, 8), np.int8)
        p.same_outputs(table, a, a[..., 0], x)
        a[0, 0, 0, 2, 0, 0, 1] = 1
        with self.assertRaises(ValueError):
            p.same_outputs(table, a, a[..., 0], x)

    def test_silent(self):
        with self.assertRaises(ValueError):
            p.read({"logits": np.zeros((2, 3))}, {})
