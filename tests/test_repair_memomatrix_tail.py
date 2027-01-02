"""CPU replay tests for four answer tokens, including Gemma's cap and aux path."""

import unittest
from types import SimpleNamespace

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    from rtm_repair_memomatrix_tail import MultiTail, days_ids
    from test_repair_memolearn_tail import Gemma4, Network, Qwen35


class Digits:
    def __init__(self):
        self.ids = {"1": [7], "2": [4], "3": [1], "4": [3]}

    def __call__(self, s, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("Special token requested")
        return SimpleNamespace(input_ids=self.ids[s])

    def decode(self, ids):
        return next(s for s, row in self.ids.items() if row == ids)


@unittest.skipIf(torch is None, "Requires PyTorch")
class TestMultiTail(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(415)
        self.x = torch.tensor([[2, 3, 4], [3, 5, 7]])
        self.ids = days_ids(Digits())

    def test_four_logits_replay_live_and_gradients(self):
        for block in (Qwen35(), Gemma4(0), Gemma4(3)):
            with self.subTest(block=type(block).__name__):
                net = Network(block, keyword=True)
                if isinstance(block, Gemma4):
                    net.keep = 1
                tail = MultiTail(net, self.ids)
                saved = tail.collect(self.x)
                self.assertEqual(saved["logits"].shape, (2, 4))
                torch.testing.assert_close(
                    tail.project(saved["final"]), saved["logits"]
                )
                delta = torch.randn_like(saved["h"], requires_grad=True)
                internal = tail.project(
                    tail.replay(saved["h"] + delta, saved["skip"], saved["aux"])
                )
                external = tail.external(saved["final"], delta)
                for replay, live in (
                    (internal, tail.live),
                    (external, tail.live_external),
                ):
                    expected, norm = live(self.x, delta)
                    self.assertFalse(expected.requires_grad)
                    torch.testing.assert_close(expected, replay)
                    torch.testing.assert_close(norm, delta.norm(dim=-1))
                    ce = torch.nn.functional.cross_entropy(replay, torch.tensor([1, 3]))
                    grad = torch.autograd.grad(ce, delta)[0]
                    self.assertTrue(grad.isfinite().all())
                    self.assertGreater(grad.norm().item(), 0)
                self.assertTrue(
                    all(
                        not p.requires_grad and p.grad is None for p in net.parameters()
                    )
                )
                torch.testing.assert_close(
                    tail.collect(self.x)["logits"], saved["logits"]
                )

    def test_head_order_zero_change_and_hook_cleanup(self):
        ids = torch.tensor(self.ids, dtype=torch.int32)
        net = Network(Gemma4(3))
        tail = MultiTail(net, ids)
        ids.zero_()
        original = net(input_ids=self.x, use_cache=False, logits_to_keep=1).logits[
            :, -1, self.ids
        ]
        zero = torch.zeros(2, tail.width)
        with self.assertRaises(ValueError):
            tail.live_external(self.x, zero[:1])
        self.assertFalse(net.lm_head._forward_pre_hooks)
        with (
            net.lm_head.register_forward_pre_hook(lambda *_: None),
            self.assertRaises(ValueError),
        ):
            tail.live_external(self.x, zero)
        logits, norm = tail.live_external(self.x, zero)
        torch.testing.assert_close(logits, original)
        torch.testing.assert_close(norm, torch.zeros(2))
        with self.assertRaises(ValueError):
            tail.external(zero, zero.long())

    def test_distinct_single_tokens_and_invalid_ids(self):
        self.assertEqual(self.ids, [7, 4, 1, 3])
        for bad in ([], [5, 6], [7], [-1]):
            tok = Digits()
            tok.ids["4"] = bad
            with self.assertRaises(ValueError):
                days_ids(tok)
        for bad in ([1, 2], [1, 2, 3, 2], [1, 2, 3, 11], [-1, 2, 3, 4], [1.0, 2, 3, 4]):
            with self.assertRaises(ValueError):
                MultiTail(Network(Qwen35()), bad)
