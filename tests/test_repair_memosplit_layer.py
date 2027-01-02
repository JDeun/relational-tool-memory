"""CPU-only checks of the split selector, value path and intervention lifetime."""

import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    from rtm_repair_memosplit_layer import Split, place


@unittest.skipIf(torch is None, "Requires PyTorch")
class SplitLayer(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(125)
        self.mem = Split(12)
        self.h = torch.randn(2, 8, 12)
        self.query = self.h[:, -1]
        state = torch.tensor([[1, -1, -1, -1, 1], [-1, -1, 1, -1, -1]])
        support = (
            torch.tensor([[3, 2, 1, 5, 3, 1, 5, 4], [5, 3, 4, 6, 5, 3, 1, 4]]) / 100
        )
        check = torch.tensor([[1, -1, -1, 1, 1], [-1, 1, -1, -1, -1]])
        self.x = torch.cat((state, support, check), dim=1)

    def test_zero_initial_trust_and_signed_match(self):
        m, h, x = self.mem, self.query, self.x
        self.assertEqual(m.trust.item(), 0)
        self.assertEqual(m.sharp.item(), 1)
        opposite = x.clone()
        opposite[:, -1].neg_()
        original = m.attention(h, x, "slot")
        self.assertTrue(torch.equal(original, m.attention(h, opposite, "slot")))
        self.assertTrue(torch.equal(original, m.attention(h, x, "noCheck")))
        with torch.no_grad():
            m.trust.fill_(0.25)
        text = m.query(h / h.norm(dim=-1, keepdim=True))
        yes = x[:, 13:17] * x[:, 17:]
        match = torch.stack((-yes, yes), dim=-1).flatten(1)
        expected = (text + 32 * x[:, 5:13] + 1.5 * match).softmax(dim=1)
        for arm in ("slot", "external"):
            torch.testing.assert_close(m.attention(h, x, arm).flatten(1), expected)
        self.assertFalse(torch.equal(m(h, x, "slot"), m(h, opposite, "slot")))

    def test_history_mask_removes_candidate_support_and_gradient(self):
        m, h, x = self.mem, self.query, self.x.clone().requires_grad_()
        altered = x.detach().clone()
        altered[:, 5:13] = torch.linspace(-1, 1, 8)
        self.assertFalse(torch.equal(m(h, x, "slot"), m(h, altered, "slot")))
        for arm in ("noHistory", "noHistoryFit"):
            result = m(h, x, arm)
            self.assertTrue(torch.equal(result, m(h, altered, arm)))
            self.assertTrue(
                torch.equal(m.attention(h, x, arm), m.attention(h, altered, arm))
            )
            dx, scale = torch.autograd.grad(result.square().sum(), (x, m.sharp))
            self.assertEqual(dx[:, 5:13].count_nonzero().item(), 0)
            self.assertEqual(scale.item(), 0)

    def test_receipts_quantity_and_ablation_isolation(self):
        m, h, x = self.mem, self.query, self.x
        with torch.no_grad():
            m.trust.fill_(0.2)
        baseline = m(h, x, "slot")
        for col in range(5):
            changed = x.clone()
            changed[:, col].neg_()
            self.assertTrue(
                torch.equal(m.attention(h, x, "slot"), m.attention(h, changed, "slot"))
            )
            self.assertFalse(torch.equal(baseline, m(h, changed, "slot")))
            if col < 4:
                self.assertTrue(
                    torch.equal(m(h, x, "noReceipts"), m(h, changed, "noReceipts"))
                )
            else:
                self.assertFalse(
                    torch.equal(m(h, x, "noReceipts"), m(h, changed, "noReceipts"))
                )
                self.assertTrue(
                    torch.equal(baseline[:, 1:], m(h, changed, "slot")[:, 1:])
                )
        for col in range(13, 18):
            changed = x.clone()
            changed[:, col].neg_()
            self.assertTrue(torch.equal(m(h, x, "noCheck"), m(h, changed, "noCheck")))
            self.assertFalse(torch.equal(baseline, m(h, changed, "slot")))
        self.assertTrue(torch.equal(m(h, x, "noQuery"), m(-h, x, "noQuery")))
        self.assertFalse(torch.equal(baseline, m(-h, x, "slot")))

    def test_same_attention_different_positions_and_restoration(self):
        m, x, h = self.mem, self.x, self.h
        before = h.clone()

        class Echo(torch.nn.Module):
            def forward(self, hidden_states, marker):
                return hidden_states, marker

        block = Echo()
        marker = object()
        slots = m(h[:, -1], x, "slot")
        self.assertEqual(slots.shape, (2, 4, 12))
        torch.testing.assert_close(m(h[:, -1], x, "external"), slots)
        for arm, where in (("slot", slice(-5, -1)), ("external", slice(-1, None))):
            expected = before.clone()
            rms = before[:, where].square().mean(-1, keepdim=True).sqrt()
            change = slots if arm == "slot" else slots.sum(1, keepdim=True)
            expected[:, where] += 0.3 * rms * change
            with place(block, m, x, arm):
                if arm == "slot":
                    actual, other = block(h, marker)
                else:
                    actual, other = block(hidden_states=h, marker=marker)
            self.assertIs(other, marker)
            torch.testing.assert_close(actual, expected)
            self.assertTrue(torch.equal(h, before))
            self.assertIs(block(h, marker)[0], h)
        with place(block, m, x, "external"):
            short, _ = block(h[:, -1:], marker)
        torch.testing.assert_close(short, expected[:, -1:])

    def test_initial_gradient_to_trust_changes_sign_with_reply(self):
        block = torch.nn.Identity()
        gradients = []
        for sign in (1, -1):
            x = self.x.clone()
            x[:, -1] *= sign
            with place(block, self.mem, x, "slot"):
                y = block(self.h)
            (grad,) = torch.autograd.grad(y.square().sum(), self.mem.trust)
            self.assertTrue(torch.isfinite(grad))
            self.assertGreater(grad.abs().item(), 1e-7)
            gradients.append(grad)
        torch.testing.assert_close(gradients[0], -gradients[1])

    def test_hooks_are_removed_after_errors(self):
        block = torch.nn.Identity()
        for mode in ("short", "bad-input", "duplicate", "missing", "raised"):
            with self.subTest(mode=mode):
                x = self.x[:, :-1] if mode == "bad-input" else self.x
                error = RuntimeError if mode == "raised" else ValueError
                with self.assertRaises(error), place(block, self.mem, x, "slot"):
                    if mode != "missing":
                        block(self.h[:, :4] if mode == "short" else self.h)
                    if mode == "duplicate":
                        block(self.h)
                    if mode == "raised":
                        raise RuntimeError("decoder failed")
                self.assertIs(block(self.h), self.h)
