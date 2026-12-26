"""CPU checks of the shared query and the two last-token destinations."""

import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    from rtm_repair_memomentor_layer import Mentor
    from rtm_repair_memoplaceone_layer import place


@unittest.skipIf(torch is None, "Requires PyTorch")
class TestPlaceOne(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(319)
        self.net = torch.nn.Module()
        self.net.lm_head = torch.nn.Identity()
        self.block = torch.nn.Identity()
        self.memory = Mentor(12)
        self.h = torch.randn(3, 7, 12, requires_grad=True)
        self.x = torch.randint(0, 2, (3, 18)).float() * 2 - 1
        self.x[:, 5:13] = torch.randn(3, 8) / 32

    def context(self, arm, observer=None):
        return place(self.net, self.block, self.memory, self.x, arm, observer)

    def test_identity_path_keeps_query_and_gradients_matched(self):
        results = {}
        for arm in ("slot", "external"):
            events = []

            def observe(q, events=events):
                self.assertFalse(q.requires_grad)
                self.assertTrue(torch.equal(q, self.h[:, -1]))
                events.append("observer")
                return q * 0

            def record(_, args, arm=arm, events=events):
                self.assertEqual(args[2], arm)
                self.assertTrue(args[0].requires_grad)
                events.append("query")

            with (
                self.memory.register_forward_pre_hook(record),
                self.context(arm, observe),
            ):
                h = self.block(self.h)
                if arm == "external":
                    self.assertIs(h, self.h)
                out = self.net.lm_head(h)
            self.assertEqual(events, ["observer", "query"])
            self.assertTrue(torch.equal(out[:, :-1], self.h[:, :-1]))
            self.assertFalse(torch.equal(out[:, -1], self.h[:, -1]))
            grads = torch.autograd.grad(
                out.square().sum(), (self.h, *self.memory.parameters())
            )
            for grad in grads:
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(grad.abs().max().item(), 0)
            results[arm] = (out, self.memory.scores, *grads)
        for a, b in zip(results["slot"], results["external"], strict=True):
            torch.testing.assert_close(a, b)

    def test_external_uses_original_query_and_destination_scale(self):
        h = self.h.detach().to(torch.bfloat16)
        before = h.clone()
        head = torch.randn_like(h) * 4
        saved = head.clone()
        change = self.memory(h[:, -1], self.x, "external").sum(1)
        last = head[:, -1].float()
        scale = last.square().mean(-1, keepdim=True).sqrt()
        expected = (last + 0.3 * scale * change).to(head.dtype)
        for dest in (head, head[:, -1:]):
            with self.context("external"):
                self.assertIs(self.block(h), h)
                result = self.net.lm_head(input=dest)
            self.assertEqual(result.dtype, head.dtype)
            self.assertTrue(torch.equal(result[:, :-1], dest[:, :-1]))
            self.assertTrue(torch.equal(result[:, -1], expected))
        self.assertTrue(torch.equal(h, before))
        self.assertTrue(torch.equal(head, saved))

    def test_keyword_hidden_states_and_other_arguments(self):
        class Echo(torch.nn.Module):
            def forward(self, hidden_states, marker):
                return hidden_states, marker

        self.block = Echo()
        token = object()
        for arm in ("slot", "noReceipts", "noQuery", "noHistory", "noCheck", "restore"):
            original = self.h.clone()
            last = self.h[:, -1]
            rms = last.square().mean(-1, keepdim=True).sqrt()
            expected = last + 0.3 * rms * self.memory(last, self.x, arm).sum(dim=1)
            with self.context(arm):
                out, marker = self.block(hidden_states=self.h, marker=token)
            self.assertIs(marker, token)
            torch.testing.assert_close(out[:, -1], expected)
            self.assertTrue(torch.equal(out[:, :-1], original[:, :-1]))
            self.assertTrue(torch.equal(self.h, original))
            with self.context(arm):
                short, marker = self.block(self.h[:, -1:], token)
            self.assertIs(marker, token)
            torch.testing.assert_close(short[:, -1], expected)

    def test_hook_cleanup_and_sequence_failures(self):
        def fail(_):
            raise RuntimeError("query inspection failed")

        for mode in (
            "missing",
            "early",
            "empty",
            "twice",
            "noHead",
            "twoHeads",
            "observer",
            "body",
        ):
            expected = RuntimeError if mode in ("observer", "body") else ValueError
            with (
                self.subTest(mode=mode),
                self.assertRaises(expected),
                self.context("external", fail if mode == "observer" else None),
            ):
                if mode == "early":
                    self.net.lm_head(self.h)
                if mode != "missing":
                    self.block(self.h[:, :0] if mode == "empty" else self.h)
                if mode == "twice":
                    self.block(self.h)
                if mode == "twoHeads":
                    self.net.lm_head(self.h)
                    self.net.lm_head(self.h)
                if mode == "body":
                    raise RuntimeError("decoder failed")
            self.assertIs(self.block(self.h), self.h)
            self.assertIs(self.net.lm_head(self.h), self.h)
        with self.assertRaises(ValueError), self.context("slot"):
            self.block(self.h)
            self.block(self.h)
        self.assertIs(self.block(self.h), self.h)
