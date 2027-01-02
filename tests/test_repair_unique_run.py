import unittest

import numpy as np
import rtm_repair_unique_run as r
import torch


class CombinedTest(unittest.TestCase):
    def setUp(self):
        self.i = np.array(list(np.ndindex(8, 2, 2, 2)))
        self.y = 1 - 2 * self.i[:, 2]

    def test_states(self):
        rows, idx = map(
            np.stack,
            zip(
                *(r.assignment(self.y, self.i, np.arange(8), k) for k in range(11)),
                strict=True,
            ),
        )
        np.testing.assert_array_equal(
            (rows != self.y).sum(-1), [0, 0, 64, 32, 32, 0, 64, 32, 32, 8, 0]
        )
        np.testing.assert_array_equal(rows[1:5], rows[5:9])
        np.testing.assert_array_equal(idx[9], np.arange(8) == 2)
        np.testing.assert_array_equal(idx[1:5, 0], np.arange(4))
        with self.assertRaises(ValueError):
            r.assignment(self.y, self.i, np.arange(8), 11)

    def test_character(self):
        torch.manual_seed(7082)
        beta = np.zeros((8, 3, 7))
        beta[:, 1, 0] = 100
        beta[:, 1, 4] = 2
        axis = torch.eye(16)[0]
        mem = r.Combined(
            torch.randn(64, 3, 16), torch.randn(64, 2, 16), self.i, self.y, beta, axis
        )
        a = torch.randn(2, 3, 16)
        s = torch.ones(2, 2, 16)
        key = torch.tensor([[0, 1], [7, 0]])
        with self.assertRaises(ValueError):
            mem(a, s, key, 2)
        mem.visible = torch.tensor([1.0, -1.0])
        after, features = mem(a, s, key, 2)
        blank, other = mem(a, s, key, 0)
        torch.testing.assert_close(blank, s)
        torch.testing.assert_close(other, features)
        target = 0.08 * torch.tanh(mem.visible)
        torch.testing.assert_close(
            (after - s)[:, :, 0], torch.stack((target, -target), 1)
        )
        torch.testing.assert_close(after[:, :, 1:], s[:, :, 1:])
        with self.assertRaises(ValueError):
            mem(a, s, torch.ones(2, 3, dtype=torch.long), 2)

    def test_route(self):
        with self.assertRaisesRegex(ValueError, "layout"):
            r.requests(
                None,
                None,
                None,
                "cpu",
                np.empty((256, 2)),
                np.zeros((256, 3)),
                np.ones(256),
                None,
                0,
            )
