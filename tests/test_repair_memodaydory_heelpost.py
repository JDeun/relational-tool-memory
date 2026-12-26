import unittest

import rtm_repair_memodaydory_heelpost as h
import torch


class HeelpostTests(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(len(set(h.schedule())), 15)
        self.assertNotIn(h.SEED, (*h.st.SEEDS, *h.fit.SEEDS))

    def test_early(self):
        torch.set_num_threads(1)
        x = torch.arange(16 * 20 * 8, dtype=torch.float64).reshape(16, 20, 8).sin()
        t = torch.arange(8).repeat_interleave(2)
        rng = h.fit.source(1121, 0)
        data = {
            "x": x,
            "tools": t,
            "history": torch.zeros(8, 4, 2, dtype=torch.bool),
            **h.b.pairs(rng),
        }
        c = {
            "theta": torch.arange(113, dtype=torch.float64).cos(),
            "table": x.new_ones(2, 4, 4),
            "compact": h.sp.prior() + 0.03,
            "compactAlpha": x.new_tensor([1.0, 0.5, 0.75, 0.1]),
        }
        net = h.fit.network(1121)
        a, b = (
            h.answer(net, c, h.law.g._paths(), data, "dual", m)
            for m in ["early", "late"]
        )
        self.assertTrue(torch.equal(a, b))
