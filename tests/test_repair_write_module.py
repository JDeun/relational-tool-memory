import unittest

import torch
from rtm_repair_write_module import DirectionWrite


class WriteTests(unittest.TestCase):
    def setUp(self):
        self.m = DirectionWrite(torch.eye(2), torch.arange(13) / 12)
        self.ends = torch.tensor(
            [[[1.0, 0.6], [-1.0, -0.2]], [[1.0, -0.2], [-1.0, 0.6]]]
        )

    def test_prefix(self):
        votes = torch.ones((2, 12), dtype=torch.bool)
        reports = torch.ones((2, 12), dtype=torch.long)
        reports[0, :8] = -1
        self.assertEqual(self.m.count(votes, reports).tolist(), [4, 12])
        reports[1, 0] = 0
        with self.assertRaises(ValueError):
            self.m.count(votes, reports)

    def test_opposite_and_tie(self):
        k = torch.tensor([[0], [6], [12]])
        z = self.m.signal(self.ends, k)
        torch.testing.assert_close(z[0], self.ends[:, 1])
        torch.testing.assert_close(z[2], self.ends[:, 0])
        torch.testing.assert_close(z[1], torch.tensor([[0.0, 0.2], [0.0, 0.2]]))
        torch.testing.assert_close(
            self.m.signal(self.ends, k, True)[1], torch.zeros((2, 2))
        )

    def test_live_shape(self):
        x = torch.tensor([[[1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [1.0, 0.0]]])
        out = self.m(x, self.ends, torch.tensor([2, 8]), torch.tensor([1.0, -1.0]))
        pair = self.m(
            x.flatten(0, 1)[:, None, :],
            self.ends.repeat_interleave(2, 0),
            torch.tensor([2, 2, 8, 8]),
            torch.tensor([[1.0], [-1.0], [1.0], [-1.0]]),
        )
        torch.testing.assert_close(pair.reshape_as(out), out)

    def test_out_of_range(self):
        with self.assertRaises(ValueError):
            self.m.signal(self.ends, torch.tensor([-1, 13]))

    def test_seed_isolation(self):
        import numpy as np
        import rtm_repair_write_run as runner

        v = {
            "two_pair": np.arange(16),
            "qwen_two": np.stack(
                (
                    self.ends.numpy().repeat(8, axis=0),
                    -self.ends.numpy().repeat(8, axis=0),
                )
            ),
        }
        for j in range(2):
            ends = runner.endpoints(v, "qwen", "two", j)
            y = self.m.signal(ends, torch.arange(13)[:, None])
            self.assertEqual(y.shape, (13, 16, 2))
            self.assertEqual(y[12, 0, 0].item(), 1 - 2 * j)
