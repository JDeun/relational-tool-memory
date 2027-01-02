import unittest

import numpy as np
import rtm_repair_apimemo_layer as m
import torch


class Replace(unittest.TestCase):
    def setUp(self):
        self.bank = m.RecordBank(
            torch.arange(2 * 2 * 2 * 18 * 3).reshape(2, 2, 2, 18, 3).float(),
            torch.arange(24).reshape(2, 2, 2, 3).float(),
        )
        self.rows = torch.arange(2)
        self.loc = torch.tensor([[1, 25, 43], [2, 26, 44]])

    def test_writes(self):
        x = torch.zeros(2, 54, 3)
        pair, summary = self.bank.read(self.rows, (1, 2))
        y, _ = m.write_spans(x, self.loc, pair)
        z, _ = m.write_summary(y, self.loc, summary)
        self.assertFalse(x.any())
        self.assertFalse(z[:, 45:].any())
        torch.testing.assert_close(z[0, 1:19], pair[0][0])
        torch.testing.assert_close(z[1, 44], summary[1])

    def test_deletion(self):
        v, d = self.bank.read(self.rows, (0, 1))
        self.assertIsNone(v[0])
        torch.testing.assert_close(d, self.bank.residual[:, 1, 0])
        with self.assertRaises(ValueError):
            self.bank.read(self.rows, (0, 0))

    def test_repair(self):
        spec = m.design()
        self.assertEqual(spec.shape, (25, 5))
        np.testing.assert_array_equal(spec[7:9], spec[23:])
        self.assertEqual(spec[19].tolist(), [0, 1, 1, 2, 1])
