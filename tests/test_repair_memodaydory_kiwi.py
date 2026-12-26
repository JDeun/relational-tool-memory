import unittest

import rtm_repair_memodaydory_kiwi as k
import torch


class TestKiwi(unittest.TestCase):
    def test_uniform(self):
        m = torch.tensor([[0.5, 0.5, 0.25, 0.25]], dtype=k.DT)
        self.assertEqual(
            k.policy(m)[0].tolist(), [k.a.answer((1,) * 8, h)[0] for h in k.a.HIST]
        )

    def test_known(self):
        for j, (r, b, c) in enumerate(k.a.HYPS):
            w = tuple(int(i == j) for i in range(8))
            m = torch.tensor([[r, b, c * (1 - r), c * r]], dtype=k.DT)
            ref = torch.tensor([[k.a.answer(w, h)[0] for h in k.a.HIST]])
            self.assertEqual(k.measure(m, m, ref)["any"], 0)

    def test_ties(self):
        vals = torch.tensor([[0.3, 0.3 + 1e-11], [0.2, 0.2 + 1e-8]], dtype=k.DT)
        self.assertEqual(k.pick(vals).tolist(), [0, 1])
