import unittest

import rtm_repair_memodaydory_woodnymph as w
import torch


class RevisionChecks(unittest.TestCase):
    def test_codes(self):
        bits = ((w.SHAPES[:, None] >> torch.arange(4)) & 1).bool()
        table = bits[torch.cartesian_prod(*[torch.arange(8)] * 3)]
        packed = w.encode(table)
        self.assertEqual(packed.unique().numel(), 512)
        for i in range(3):
            for j in range(4):
                self.assertTrue(torch.equal(w.decode(packed, i, j), table[:, i, j]))

    @torch.no_grad()
    def test_repair(self):
        axis = torch.eye(8, dtype=w.D)[0]
        law = w.m.Law(strength=1.6)
        p = w.m.Params(axis, law)
        d, ask, t = w.m.trial(26995001, 3, axis, law)
        model = w.e.Exchange(p, "warm")
        net = w.e.Exchange(p, "cold")
        log, _, _ = w.m.acquire(d, ask, p, w.g.PRICE)
        rep = w.reports(d, p, log, t, net, model)
        row = w.edited(
            d, ask, t, p, axis, net, model, torch.ones(2, dtype=w.D), 26995003
        )
        stats = w.summary([{"along": row, "across": row, "report": rep}])
        self.assertEqual(stats["along"]["rows"]["none"]["reads"], 12)
        self.assertLess(row["max_error"], 1e-9)
        self.assertEqual(stats["report"]["direct"]["n"], 6)
