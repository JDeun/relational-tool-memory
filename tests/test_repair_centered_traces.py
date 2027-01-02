import unittest

import numpy as np
from rtm_repair_centered_traces import reconstruct


class ReceiptTests(unittest.TestCase):
    def test_only_selected(self):
        selected = np.array([[1, -1, 0, 1]])
        a = reconstruct(selected, np.array([[0, -1, 0, 1]]))
        b = reconstruct(selected, np.array([[1, -1, 0, 1]]))
        np.testing.assert_array_equal(a[..., 0], b[..., 0])
        self.assertGreater(a[0, 1, 1], b[0, 1, 1])
        self.assertEqual(a[0, 0, 1], 1.0)
        self.assertEqual(b[0, 0, 1], -1.0)
        self.assertEqual(a[0, 3, 1], -1.0)

    def test_future(self):
        s = np.array([[0, 1, 0, 1]])
        a = reconstruct(s, np.array([[0, 1, 0, 1]]))
        b = reconstruct(s, np.array([[0, 1, 0, 0]]))
        np.testing.assert_array_equal(a[:, :3], b[:, :3])
