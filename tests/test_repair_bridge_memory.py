"""Synthetic checks of signed evidence propagation and graph isolation."""

import unittest
from itertools import product

import torch
from rtm_repair_bridge_memory import SignedMemory


class SignedMemoryTest(unittest.TestCase):
    def setUp(self):
        # IDs deliberately overlap across the two independent namespaces.
        self.source = torch.tensor([[50, -4, -4, 50, 21, 21]])
        self.context = torch.tensor([[90, 90, -4, 50, 50, -4]])
        self.query = torch.tensor([[50, -4]])
        self.sign = torch.tensor([[1.0, -1, 1, -1, -1, 1]])
        self.memory = SignedMemory()

    def test_every_sign_pattern_with_independent_edge_permutations(self):
        signs = torch.tensor(list(product((-1.0, 1.0), repeat=6)))
        n = len(signs)
        order = torch.rand(n, 6, generator=torch.Generator().manual_seed(6148)).argsort(
            1
        )
        a, b = signs[:, :3].prod(1), signs[:, 3:].prod(1)
        expected = torch.stack(((a + b) / 2, a * b), 1)
        actual = self.memory(
            self.source.expand(n, -1).gather(1, order),
            self.context.expand(n, -1).gather(1, order),
            signs.gather(1, order),
            self.query.expand(n, -1),
        )
        self.assertEqual(len(list(self.memory.parameters())), 0)
        self.assertTrue(torch.equal(actual, expected))

    def test_renaming_and_swapped_endpoint_roles(self):
        for learned in (True, False):
            model = SignedMemory(learned)
            expected = model(self.source, self.context, self.sign, self.query)
            same = model(
                torch.tensor([[2.5, 7, 7, 2.5, -10, -10]]),
                torch.tensor([[0.0, 0, 12, 2.5, 2.5, 12]]),
                self.sign,
                torch.tensor([[2.5, 12]]),
            )
            reverse = model(self.context, self.source, self.sign, self.query.flip(1))
            self.assertTrue(torch.equal(expected, same))
            self.assertTrue(torch.equal(expected, reverse))

    def test_correction_and_exact_replay(self):
        changed = self.sign.clone()
        changed[0, 1] *= -1
        before, corrected, restored = (
            self.memory(self.source, self.context, signs, self.query)
            for signs in (self.sign, changed, self.sign.clone())
        )
        self.assertEqual(before.tolist(), [[0.0, -1.0]])
        self.assertEqual(corrected.tolist(), [[1.0, 1.0]])
        self.assertTrue(torch.equal(before, restored))

    def test_differentiable_edges(self):
        signs = self.sign.requires_grad_()
        mean, agreement = self.memory(self.source, self.context, signs, self.query)[0]
        (mean + 2 * agreement).backward()
        expected = torch.tensor([[-2.5, 2.5, -2.5, 1.5, 1.5, -1.5]])
        torch.testing.assert_close(signs.grad, expected)

    def test_two_shared_parameters_have_the_analytic_gradients(self):
        model = SignedMemory(learned=True)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 2)
        self.assertAlmostEqual(model.positive.item(), 0.6)
        self.assertAlmostEqual(model.negative.item(), -0.6)
        mean, agreement = model(self.source, self.context, self.sign, self.query)[0]
        self.assertEqual(mean.item(), 0.0)
        self.assertAlmostEqual(agreement.item(), -(0.6**6))
        # For this sign pattern the path products are p²n and pn².
        (mean + 2 * agreement).backward()
        self.assertAlmostEqual(model.positive.grad.item(), -0.18 - 6 * 0.6**5, places=6)
        self.assertAlmostEqual(model.negative.grad.item(), -0.18 + 6 * 0.6**5, places=6)
        with torch.no_grad():
            model.positive.fill_(0.5)
            model.negative.fill_(-0.25)
        actual = model(self.source, self.context, self.sign, self.query)
        self.assertEqual(actual.tolist(), [[-1 / 64, -1 / 512]])

    def test_invalid_or_shared_edges(self):
        for position, value in (
            (0, -4),  # Query itself appears in history.
            (1, 99),  # No matching edge to the source.
            (3, 90),  # Both first edges lead to the same context.
            (4, 90),  # One first edge would be reused.
            (5, 0),  # Missing final edge.
        ):
            context = self.context.clone()
            context[0, position] = value
            with self.subTest(position=position), self.assertRaises(ValueError):
                self.memory(self.source, context, self.sign, self.query)
        shared = self.source.clone()
        shared[0, 4:] = -4
        with self.assertRaises(ValueError):
            self.memory(shared, self.context, self.sign, self.query)

    def test_validate_shapes_types_and_missing_values(self):
        args = [self.source, self.context, self.sign, self.query]
        for i, tensor in enumerate(args):
            altered = args.copy()
            altered[i] = tensor[:, :-1]
            with self.assertRaises(ValueError):
                self.memory(*altered)
        for sign in (self.sign.long(), self.sign * 0, self.sign * float("nan")):
            with self.assertRaises(ValueError):
                self.memory(self.source, self.context, sign, self.query)
        source = self.source.float()
        source[0, 0] = float("inf")
        with self.assertRaises(ValueError):
            self.memory(source, self.context.float(), self.sign, self.query.float())
