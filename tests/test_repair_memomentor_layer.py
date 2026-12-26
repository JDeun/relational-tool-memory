"""CPU comparison of the original split reader and supervised selection."""

import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    from rtm_repair_memomentor_layer import Mentor, objective
    from rtm_repair_memosplit_layer import Split


@unittest.skipIf(torch is None, "Requires PyTorch")
class MentorLayer(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(147)
        self.mem = Mentor(10)
        self.h = torch.randn(6, 10)
        self.x = torch.randint(2, (6, 18)).float() * 2 - 1
        self.x[:, 5:13] = torch.randn(6, 8) / 32

    def test_shared_inference_weights_and_candidate_outputs(self):
        with torch.no_grad():
            self.mem.trust.fill_(0.375)
        previous = Split(10)
        previous.load_state_dict(self.mem.state_dict(), strict=True)
        for arm in (
            "slot",
            "prior",
            "external",
            "noReceipts",
            "noQuery",
            "restore",
            "noHistory",
            "noCheck",
        ):
            with self.subTest(arm=arm):
                expected = previous.attention(self.h, self.x, arm)
                actual = self.mem.attention(self.h, self.x, arm)
                self.assertEqual(self.mem.scores.shape, (6, 8))
                self.assertTrue(torch.equal(expected, actual))
                self.assertTrue(
                    torch.equal(self.mem.scores.softmax(1), expected.flatten(1))
                )
                self.assertTrue(
                    torch.equal(
                        self.mem(self.h, self.x, arm), previous(self.h, self.x, arm)
                    )
                )
        self.assertNotIn("scores", self.mem.state_dict())

    def test_both_losses_ignore_the_diagnostic(self):
        logits = torch.randn(6, 2, requires_grad=True)
        scores = torch.randn(6, 8, requires_grad=True)
        y = torch.tensor([0, -100, 1, 1, -100, 0])
        # Even a relation outside the vocabulary must not be read on a masked row.
        rule = torch.tensor([1, 91, 6, 2, 73, 3])
        keep = y != -100
        action, selection = objective(logits, scores, y, rule)
        for loss, values, labels in ((action, logits, y), (selection, scores, rule)):
            expected = (
                -values[keep].log_softmax(1)[torch.arange(4), labels[keep]].mean()
            )
            torch.testing.assert_close(loss, expected)
        (action + selection).backward()
        for values, labels in ((logits, y), (scores, rule)):
            self.assertEqual(values.grad[~keep].count_nonzero().item(), 0)
            expected = values[keep].detach().softmax(1)
            expected[torch.arange(4), labels[keep]] -= 1
            torch.testing.assert_close(values.grad[keep], expected / 4)
        self.assertEqual(rule[1].item(), 91)

    def test_selection_gradient_updates_selector_only(self):
        x = self.x
        self.mem(self.h, x, "slot")
        labels = torch.tensor([1, 6, 0, 7, 3, 5])
        y = torch.tensor([1, 0, -100, 1, 0, 1])
        _, selection = objective(torch.zeros(6, 2), self.mem.scores, y, labels)
        selection.backward()
        ds = self.mem.scores.detach().softmax(1)
        ds[torch.arange(6), labels] -= 1
        ds[y == -100] = 0
        ds /= 5
        match = x[:, 13:17] * x[:, 17:]
        signed = torch.stack((-match, match), dim=-1).flatten(1)
        torch.testing.assert_close(self.mem.trust.grad, (6 * signed * ds).sum())
        torch.testing.assert_close(self.mem.sharp.grad, (32 * x[:, 5:13] * ds).sum())
        self.assertGreater(self.mem.trust.grad.abs().item(), 1e-6)
        self.assertGreater(self.mem.query.weight.grad.norm().item(), 0)
        for layer in (self.mem.read, self.mem.write):
            for parameter in layer.parameters():
                self.assertIsNone(parameter.grad)

    def test_reject_inconsistent_supervision(self):
        fields = [
            torch.randn(6, 2),
            torch.randn(6, 8),
            torch.zeros(6, dtype=torch.long),
            torch.ones(6, dtype=torch.long),
        ]
        for i in range(4):
            wrong = fields.copy()
            wrong[i] = fields[i][:-1]
            with self.subTest(field=i), self.assertRaises(ValueError):
                objective(*wrong)
