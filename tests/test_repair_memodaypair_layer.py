"""Synthetic CPU checks for sequential delivery probes and receipt revisions."""

import unittest
from itertools import product

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    import rtm_repair_memodaypair_layer as layer
    from rtm_repair_memomatrix_tail import MultiTail
    from test_repair_memolearn_tail import Network, Qwen35


@unittest.skipIf(torch is None, "Requires PyTorch")
class DayPairLayerTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(477)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.row = torch.arange(4)
        self.item = 4 + self.row
        a = (self.row[:, None, None] + self.row[None, :, None] + torch.arange(8)) % 4
        h = a[:, 0].clone()
        h[:, 4] = a[:, 2, 4]
        second = (self.row[:, None] + torch.tensor([1, 3, 2, 1])) % 4
        self.data = layer.dataset(
            {"a": a, "h": h, "first": self.row, "second": second}, "cpu", train=False
        )
        self.memory = layer.Revision()
        with torch.no_grad():
            self.memory.match.copy_(torch.eye(4) * 0.3)
            self.memory.observe.copy_(torch.eye(4) * 2)

    def inputs(self, branches):
        return layer.inputs(self.data, self.row, torch.tensor(branches), self.item)

    def test_all_branches_and_adaptive_second_sku(self):
        tree = [
            (None, None),
            *((r, None) for r in range(4)),
            *product(range(4), repeat=2),
        ]
        branches = torch.arange(len(tree)).repeat(4)
        rows = self.row.repeat_interleave(len(tree))
        a, h, probes, answers, item = layer.inputs(self.data, rows, branches, rows + 4)
        torch.testing.assert_close(a, self.data[0][rows])
        torch.testing.assert_close(h, self.data[1][rows])
        torch.testing.assert_close(item, rows + 4)
        expected = torch.zeros(84, 2, 4)
        for i, (first, second) in enumerate(tree * 4):
            account = rows[i].item()
            self.assertEqual(probes[i, 0].item(), account)
            if first is not None:
                expected[i, 0, first] = 1
                sku = (account + [1, 3, 2, 1][first]) % 4
                self.assertEqual(probes[i, 1].item(), sku)
            if second is not None:
                expected[i, 1, second] = 1
        torch.testing.assert_close(answers, expected)
        # Same second receipt, different first receipt and hence different probe.
        self.assertTrue((probes[5::21, 1] != probes[9::21, 1]).all())

    def test_absent_receipts_do_not_change_the_prediction(self):
        net = layer.base.Direct()
        net.memory = self.memory
        for branches in ([0] * 4, [1, 2, 3, 4]):
            args = self.inputs(branches)
            a, h, probe, answer, item = args
            absent = answer.sum(-1) == 0
            changed = (probe + absent.long()) % 4
            logits, _, trace = net(args)
            other, _, again = net((a, h, changed, answer, item))
            torch.testing.assert_close(logits, other, atol=0, rtol=0)
            torch.testing.assert_close(trace, again, atol=0, rtol=0)
            # A missing second receipt must be identical to stopping after one.
            short, _, before = net((a, h, probe[:, :1], answer[:, :1], item))
            torch.testing.assert_close(logits, short, atol=0, rtol=0)
            torch.testing.assert_close(trace[:, -12:], before[:, -12:], atol=0, rtol=0)
            if not any(branches):
                empty, _, prior = net((a, h, probe[:, :0], answer[:, :0], item))
                torch.testing.assert_close(logits, empty, atol=0, rtol=0)
                torch.testing.assert_close(trace[:, -12:-8], prior, atol=0, rtol=0)
                self.assertEqual(trace[:, -8:].count_nonzero().item(), 0)

    def test_correct_second_receipt_restores_internal_write_and_logits(self):
        tail = MultiTail(Network(Qwen35()), [1, 2, 3, 4])
        tokens = torch.stack((self.row, self.item), dim=1)
        rec = tail.collect(tokens)
        net = layer.base.Adapter(tail.width)
        net.memory = self.memory

        def run(branches):
            logits, delta, trace = layer.response(
                net, tail, rec, self.inputs(branches), "internal"
            )
            live, _ = tail.live(tokens, delta)
            torch.testing.assert_close(logits, live)
            return logits, delta, trace

        good = run([5, 9, 13, 17])
        stale = run([6, 10, 14, 18])
        restored = run([5, 9, 13, 17])
        torch.testing.assert_close(good[2][:, :17], stale[2][:, :17], atol=0, rtol=0)
        for original, wrong, corrected in zip(good, stale, restored, strict=True):
            self.assertGreater((original - wrong).abs().max().item(), 1e-7)
            torch.testing.assert_close(original, corrected, atol=0, rtol=0)

        torch.nn.functional.cross_entropy(restored[0], self.row).backward()
        for name, parameter in self.memory.revise.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertGreater(parameter.grad.norm().item(), 0, name)
        self.assertTrue(all(p.grad is None for p in tail.net.parameters()))
