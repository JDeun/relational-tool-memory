import unittest

import rtm_repair_memodaydory_azuretern as m
import torch


class Writes(unittest.TestCase):
    def test_zero(self):
        self.assertEqual(m.example(), [1.5 + 3 / 1024, 1.5 - 3 / 1024, 1.5, 1.5])

    def test_small(self):
        x = torch.full((3, 4), 1.5)
        r = torch.full_like(x, 0.125)
        q, _, _ = m.options(x, r, torch.eye(4), torch.eye(4))
        self.assertTrue(torch.equal(q["bf"], q["patch"]))
        for key in ("early", "half", "delta", "big"):
            self.assertTrue(torch.equal(r, q[key]))
