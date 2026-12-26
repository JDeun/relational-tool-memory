import unittest

import rtm_repair_memodaydory_moonsail as m
import torch


class MoonsailTest(unittest.TestCase):
    def test_schedule(self):
        jobs = list(m.schedule())
        self.assertEqual(len(jobs), 36)
        self.assertEqual(len(set(jobs)), 36)
        self.assertEqual([i[2] for i in jobs[:6]], list(m.METHODS))

    def test_amend(self):
        c = torch.tensor([[0, 0, 1, 0], [1, 1, 0, 1]])
        z = m.u.Record(c, torch.zeros(2, 4, 2, dtype=torch.long), torch.tensor([0, 1]))
        self.assertEqual(m.amend(z).c.tolist(), [[0, 1, 1, 0]])
        self.assertEqual(c[0, 1], 0)

    def test_reuse(self):
        c = torch.tensor([[0, 0, 1, 0], [1, 1, 0, 1]])
        z = m.u.Record(c, torch.zeros(2, 4, 2, dtype=torch.long), torch.tensor([0, 1]))
        ids = torch.tensor([0, 0, 1, 0, 1, 1, 1, 0])
        packet = m.b.pack(torch.arange(4).repeat(2))
        signals = torch.tensor([[0, 1, 0], [1, 0, 1]])
        for modes in m.REQUEST.values():
            bank = m.u.bank(z, m.u.CONTEXT, modes)
            a = m.reply(bank, modes, packet, ids, signals, True)
            b = m.reply(bank, modes, packet, ids, signals, False)
            self.assertTrue(torch.equal(a, b))
            self.assertEqual(a[0].tolist(), [0, 1, 2, 3] * 2)

    def test_hits(self):
        out = torch.tensor([[[0, 1, 0], [0, 1, 2], [0, 2, 1], [3, 2, 2]]])
        value = m.assess(out, torch.tensor([[0, 3, 2]]), (0, 1))
        self.assertEqual(
            value, {"hits": [5, 3], "pairs": [2, 1], "actions": [1, 1, 1, 0]}
        )


if __name__ == "__main__":
    unittest.main()
