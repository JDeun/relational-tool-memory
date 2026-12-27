import unittest

import rtm_repair_memodaydory_mayfly as m
import torch


class Precision(unittest.TestCase):
    def test_vote(self):
        self.assertEqual(
            m.vote(torch.tensor([0.0, -1.0, 1e-10, 1.0])).tolist(), [0, -1, 0, 1]
        )

    def test_small(self):
        b = torch.tensor([[0.0, -0.25, 0.5, 0.0, 0.25]], dtype=m.DT)
        k, v, d, q = m.a.parameters(b)
        params = m.a.d.unit(k).repeat_interleave(2, -2), v, d, q
        ref = m.a.reference(b)[:, 1:]
        for path in m.PATHS:
            for stride in (0, 2):
                z = m.track(b, ref, params, m.DT, path, stride)
                self.assertTrue(z["passes"])
                self.assertEqual(z["valid_steps"], 5)

    def test_lost(self):
        ref = torch.zeros(1, 2, 4, 2, dtype=m.DT)
        z = m.summarize(ref, ref, torch.tensor([[True, False]]), torch.tensor([2]))
        self.assertFalse(z["passes"])
        self.assertEqual(z["first_lost"], 2)

    def test_wrong_direction(self):
        ref = torch.ones(1, 2, 4, 2, dtype=m.DT)
        z = m.summarize(
            -ref, ref, torch.ones(1, 2, dtype=torch.bool), torch.tensor([0])
        )
        self.assertEqual(z["sign_changes"], 2)
