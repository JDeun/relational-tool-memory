import unittest

import rtm_repair_memodaydory_fernshoalwren as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(344166001, 344166002))
        self.assertEqual(len(z["histories"]), 8)
        for s in z["steps"]:
            for i, c in enumerate(s["combinations"]):
                self.assertEqual(sum(c), 4096)
                self.assertGreater(
                    c[own.a.q.rank(own.np.array(s["probabilities"]["recent"][i]))], 0
                )
            self.assertLess(max(s["errors"]), 1.0e-10)

    def test_order(self):
        x = torch.arange(32 * 9, dtype=torch.float64).reshape(1, 2, 2, 8, 9)
        self.assertTrue(torch.equal(own.combine(x), own.joint.combine(x)))
        p = torch.tensor(
            [
                [0.5 - 4e-13, 0.5 + 4e-13, 0.0, 0.0],
                [0.5 - 6e-13, 0.5 + 6e-13, 0.0, 0.0],
            ],
            dtype=torch.float64,
        )
        self.assertEqual(own.rank(p).tolist(), [0, 1])
