import unittest

import rtm_repair_memodaydory_hazelparktern as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(388566001, 388566002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        w = torch.tensor(
            [
                [0.5, 0.25, 0.0625, 0.0625, 0.0625, 0.0625],
                [0.45, 0.25, 0.1125, 0.0625, 0.0625, 0.0625],
            ],
            dtype=torch.float64,
        )
        v = own.Evidence().other(w)
        self.assertEqual(v.argmax(1).tolist(), [0, 2])
        self.assertTrue(bool((v > 0).all()))
        self.assertTrue(torch.allclose(v.sum(1), torch.ones(2, dtype=w.dtype)))
