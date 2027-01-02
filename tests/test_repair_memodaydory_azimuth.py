import unittest

import rtm_repair_memodaydory_azimuth as a
import torch


class AzimuthTest(unittest.TestCase):
    def test_follow(self):
        history = torch.tensor([[[[1, 1], [1, 1]]]])
        self.assertEqual(
            a.targets(history).tolist(), [[[127 / 128, -1 / 128], [1, 0.25]]]
        )

    def test_reference(self):
        history = torch.tensor([[[[0, 0], [0, 0]]]])
        self.assertEqual(
            a.targets(history).tolist(), [[[-1 / 128, -129 / 128], [0, -0.75]]]
        )

    def test_exchangeable(self):
        data = torch.tensor([[[[1, 0], [1, 1]], [[1, 1], [0, 1]]]])
        self.assertTrue(torch.equal(a.targets(data), a.targets(data.flip(-1))))

    def test_soft(self):
        v = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
        self.assertLess(a.objective(v, v, True), a.objective(v, v, False))
