import unittest

import rtm_repair_memodaydory_cougar as c
import torch


class Patch(unittest.TestCase):
    def test_replace(self):
        w = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]], dtype=c.l.DT)
        v = torch.tensor([[1, 0, 0, -1]] * 2, dtype=c.l.DT)
        torch.testing.assert_close(
            c.projected_state(w, v), torch.tensor([-0.3, 0.3], dtype=c.l.DT)
        )
        torch.testing.assert_close(c.projected_state(w, v), c.l.direct_sum(w, v))

    def test_error(self):
        x = torch.ones(2, dtype=c.l.DT)
        self.assertEqual(c.differences(x, -x), 2.0)
        for y in [x[:1], x * float("nan")]:
            with self.assertRaises(ArithmeticError):
                c.differences(x, y)
