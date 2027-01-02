import unittest

import numpy as np
import rtm_repair_aliasbind_run as runner
import torch


class AliasModule(unittest.TestCase):
    def test_rewrite_and_recover(self):
        m = runner.AliasMemory()
        raw = np.array([[1, 1, 0], [1, -1, -1], [-1, 1, 1]])
        m.replace(raw)
        x = torch.arange(36.0).view(6, 2, 3)
        y, d = m(x, [0, 1, 2])
        torch.testing.assert_close(y[:, :-1], x[:, :-1])
        torch.testing.assert_close(y[:, -1], x[[0, 1, 3, 2, 4, 5], -1])
        self.assertTrue((d[1] > 0).all() and not d[::2].any())
        raw[:] = [1, 1, 0]
        torch.testing.assert_close(m(x, [0, 1, 2])[0], y)
        m.replace(raw)
        torch.testing.assert_close(m(x, [0, 1, 2])[0], x)

    def test_no_hidden_or_skipped_probe(self):
        m = runner.AliasMemory()
        for bad in ([[1, 1, 1]], [[1, -1, 0]], [[0, -1, 1]], [[1, -1, 1.5]], [[1, 1]]):
            with self.assertRaises(ValueError):
                m.replace(bad)

    def test_order_selection(self):
        m = runner.AliasMemory()
        m.replace([[-1, -1, 0], [1, 1, 0]])
        x = torch.randn(4, 3, 7)
        torch.testing.assert_close(m(x, [1, 0])[0][:, -1], x[[0, 1, 3, 2], -1])
        for idx in ([0, 0], [1], [-1, 0], [1, 2]):
            with self.assertRaises(ValueError):
                m(x, idx)
