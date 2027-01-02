import unittest

import rtm_repair_memodaydory_flowerpiercer as f
import torch


class Transfer(unittest.TestCase):
    def test_orientation(self):
        a, b = f.q.c.t.geometry(14103497, f.ANGLE)
        self.assertLess(abs(float(a @ b)), 1e-12)

    def test_prefix(self):
        v = torch.eye(8, dtype=f.q.m.g.D)[0] * 5

        class Easy:
            def __call__(self):
                return 1, torch.stack((v, v))

        records, full = f.q.sample(Easy(), v)
        self.assertEqual(len(full.setting), 32)
        self.assertTrue(all(len(r.setting) == 1 for r in records.values()))
