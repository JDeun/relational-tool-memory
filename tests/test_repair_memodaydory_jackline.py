"""JACKLINE broadcast and carry checks on hand inputs only."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_jackline as jl
    from rtm_repair_memodaydory_model import Dory
    from rtm_repair_memodaydory_wake import fixture


@unittest.skipIf(torch is None, "requires torch")
class Jackline(unittest.TestCase):
    def setUp(self):
        cfg, weights, _ = fixture(682, rows=1, length=1)
        self.net = Dory(cfg, weights)
        self.prefix = torch.arange(-36, 36, dtype=torch.float64).view(3, 3, 8) / 9

    def test_shared_prefix_immutable_and_row_order(self):
        state = jl.cache.prepare(self.net, self.prefix)
        original = [tensor.clone() for tensor in state]
        x = self.prefix[:, 0].flip(-1)
        y = self.prefix[:, -1] * -0.5
        slots = torch.cat((x, y))
        first = jl.shared_finish(self.net, state, slots)
        second = jl.shared_finish(self.net, state, torch.cat((x, -y)))
        self.assertTrue(torch.equal(first[:3], second[:3]))
        self.assertFalse(torch.equal(first[3:], second[3:]))
        expected = torch.cat([jl.cache.finish(self.net, state, z) for z in (x, y)])
        torch.testing.assert_close(first, expected, rtol=0, atol=1e-9)
        for a, b in zip(state, original, strict=True):
            self.assertTrue(torch.equal(a, b))
        with self.assertRaises(ValueError):
            jl.shared_finish(self.net, state, x)

    def test_replay_states_and_payload(self):
        head = torch.arange(-12, 5, dtype=torch.float64) / 9
        batch = (
            self.prefix,
            torch.tensor([[0.5, 0.25], [-2, 1], [0.75, -0.5]], dtype=torch.float64),
            torch.tensor(
                [[1, -1, 1, 1], [1, 1, -1, -1], [-1, -1, 1, 1]], dtype=torch.float64
            ),
        )
        originals = [t.clone() for t in batch]
        refs = jl.th.references(self.net, head, batch)
        for mode in jl.MODES:
            out = torch.empty((4, 3), dtype=torch.float64)
            sizes, _, _ = jl._replay(self.net, head, batch, mode, out, refs)
            first, final = (v * 3 // 16 for v in jl.EXPECTED[mode])
            self.assertEqual(sizes, (first, final, max(first, final)))
            for x, y in zip(batch, originals, strict=True):
                self.assertTrue(torch.equal(x, y))

    def test_order_and_metrics(self):
        self.assertEqual(len(set(jl.order())), 15)
        self.assertEqual(
            [m for _, m in list(jl.order())[::5]], ["serial", "shared", "direct"]
        )
        self.assertEqual(jl.SEED, 1514101)
        self.assertNotEqual(jl.SEED, jl.th.SEED)
        rows = {m: {"rows": [dict.fromkeys(jl.base.METRICS, 2)] * 3} for m in jl.MODES}
        outputs = {m: torch.zeros(1) for m in jl.MODES}
        rows["shared"]["rows"] = [dict.fromkeys(jl.base.METRICS, 1) for _ in range(3)]
        rows["shared"]["rows"][1]["peak"] = 2
        result = jl.comparisons(rows, outputs)["sharedVsPacked"]
        self.assertTrue(result["timePass"])
        self.assertFalse(result["pass"])
        outputs["packed"].fill_(1e-12)
        with self.assertRaises(ArithmeticError):
            jl.comparisons(rows, outputs)
        with self.assertRaises(ValueError):
            jl.check({"rows": []})
