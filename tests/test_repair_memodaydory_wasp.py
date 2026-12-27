import unittest

import rtm_repair_memodaydory_wasp as z
import torch


class Block(unittest.TestCase):
    def test_initial(self):
        b = torch.tensor([[0.2]], dtype=z.a.DT)
        state = torch.tensor(
            [[[0.2, -0.1], [0.2, 0.12], [0.3, -0.26], [0.3, 0.25]]], dtype=z.a.DT
        )
        first = z.a.read(z.a.d.recurrent, z.restart(b, state))[:, 0]
        torch.testing.assert_close(first, z.INIT * state, rtol=0, atol=1e-10)

    def test_partial(self):
        b = torch.tensor([[0.3, 0.2, -0.3, 0.0, 0.3]], dtype=z.a.DT)
        y, report = z.process(b, 2)
        self.assertEqual(report["extra_tokens_per_scan"], 3)
        self.assertEqual(report["largest_square_per_head"], 81)
        torch.testing.assert_close(y, z.a.reference(b)[:, 1:])

    def test_bad(self):
        with self.assertRaises(ValueError):
            z.process(torch.zeros(1, 2), 0)
