import unittest

import numpy as np
import torch
from rtm_repair_tagbank_layer import TagBank, labels


class TagLayer(unittest.TestCase):
    def test_local_reversal(self):
        idx = np.array(list(np.ndindex(8, 2, 2, 2)))
        receipt = 1 - 2 * idx[:, 2]
        order = np.arange(64).reshape(16, 4)[:, [2, 1, 0, 3]]
        route = idx[::4, :2]
        arr = np.stack([labels(k, route, order, receipt, idx[:, 3]) for k in range(16)])
        np.testing.assert_array_equal(arr[1:7], arr[8:14])
        np.testing.assert_array_equal(arr[8], -arr[9])
        np.testing.assert_array_equal(arr[8], arr[15])
        np.testing.assert_array_equal(arr[14, 4:6], arr[9, 4:6])
        np.testing.assert_array_equal(arr[:, :, 0], -arr[:, :, 1])
        self.assertEqual((arr[14] != arr[8]).sum(), 16)
        with self.assertRaises(ValueError):
            labels(4, route, order[::-1], receipt, idx[:, 3])

    def test_bank_replacement(self):
        bank = torch.randn(64, 3, 32)
        memory = TagBank(bank)
        eps = torch.arange(4).view(1, 4)
        x = bank[eps, 0].clone()
        signs = torch.tensor([[1, -1, 1, 0]])
        out, n, _ = memory(x, eps, signs, "contextual")
        torch.testing.assert_close(out, bank[eps, [[1, 2, 1, 0]]])
        self.assertEqual(n[0, -1], 0)
        shared, _, _ = memory(x, eps, signs, "shared")
        torch.testing.assert_close((shared - x)[0, 0], (shared - x)[0, 2])
        torch.testing.assert_close(memory(x, eps, signs, "off")[0], x)
        with self.assertRaises(ValueError):
            memory(x, eps, signs * 2, "contextual")
