import unittest

import rtm_repair_memodaydory_sampan as s
import torch


class SampanTest(unittest.TestCase):
    def test_fixed_grid(self):
        for modes in s.p.REQUESTS:
            signal = torch.zeros(2, 4, len(modes), dtype=torch.long)
            log = s.p.Log(signal, signal[:, :3], 1)
            table = s.p.first(modes)
            store = s.dictionary(log, table)
            ids = torch.arange(32) // 16
            code = (torch.arange(32) % 16).to(torch.uint8)
            packet = s.r.pack(code, 4)
            d = s.apply(store, packet, ids)
            pi, prob = s.p.filter_log(log)
            y = s.r.decode(packet, 4, s.c.matrix(pi, table), ids)
            expected = s.n.plan(
                y, prob[ids], "single" if len(modes) == 1 else "balanced"
            )
            self.assertTrue(torch.equal(d.pick, expected.pick))
            self.assertTrue(torch.equal(d.action, expected.action))

    def test_disjoint_revisions(self):
        t = torch.zeros(2, 4, 2, dtype=torch.long)
        log = s.p.Log(t, t[:, :3], 1)
        alt = s.change(log, 1)
        self.assertEqual(alt.s.sum().item(), 2)
        self.assertTrue(torch.equal(alt.s[:, :, 1], log.s[:, :, 1]))
        self.assertTrue(torch.equal(s.change(alt, 1).s, log.s))
        self.assertRaises(ValueError, s.change, alt, 3)

    def test_policy_tradeoff(self):
        mass = torch.zeros(4, 2, dtype=torch.double)
        ids = torch.zeros(4, dtype=torch.long)

        def book(j):
            v = torch.zeros(1, 16, 4, dtype=torch.double)
            v[0, j, 0] = 1
            return s.Dictionary(None, None, v)

        packet, _ = s.choose(mass, ids, [book(3), book(7), book(7), book(7)])
        for key, j in zip(s.STYLES, [0, 3, 7], strict=True):
            self.assertEqual(s.r.unpack(packet[key], 4).tolist(), [j] * 4)

    def test_replay(self):
        t = torch.ones(1, 4, 1, dtype=torch.long)
        log = s.p.Log(t, t[:, :3], 0)
        packet = {"a": s.r.pack(torch.tensor([0, 5, 10, 15], dtype=torch.uint8), 4)}
        a, b = s.restore(packet, torch.zeros(4, dtype=torch.long), log, s.p.first((0,)))
        self.assertEqual(a["a"].action.shape, b["a"].action.shape)
