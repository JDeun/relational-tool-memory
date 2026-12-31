import unittest

import rtm_repair_memodaydory_slateelmthrush as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(374366001, 374366002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        q = torch.tensor(
            [
                [0.75, 0.05, 0.05, 0.05, 0.05, 0.05],
                [0.6, 0.1, 0.1, 0.1, 0.05, 0.05],
                [0.1, 0.08, 0.12, 0.19, 0.3, 0.21],
            ],
            dtype=torch.float64,
        )
        rule = own.Second()
        result = rule.select(q.roll(1, 0), q)
        expect = q.new_tensor(
            [
                [1, 0, 0, 0, 0, 0],
                [6 / 7, 1 / 7, 0, 0, 0, 0],
                [0, 0, 0, 0, 30 / 51, 21 / 51],
            ]
        )
        torch.testing.assert_close(result, expect)
        other = rule.controls(q.roll(1, 0), q)
        torch.testing.assert_close(other["pre"], expect.roll(1, 0))
        self.assertEqual((other["two"] > 0).sum(1).tolist(), [2] * 3)
        torch.testing.assert_close(
            other["flat_two"], (other["two"] > 0).to(q.dtype) / 2
        )
        torch.testing.assert_close(other["hard_pre"], other["hard"].roll(1, 0))
