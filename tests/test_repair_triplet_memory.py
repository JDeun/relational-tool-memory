"""Independent synthetic codebook and differentiation checks for triple selection."""

import unittest
from itertools import combinations, permutations

import torch
from rtm_repair_triplet_memory import TripletMemory, candidates


def sample(size=6):
    source = torch.tensor([[4, 3, 3, 4, 2, 2, 4, 5, 5]])[:, :size]
    context = torch.tensor([[8, 8, 7, 9, 9, 7, 2, 2, 7]])[:, :size]
    sign = torch.tensor([[1.0, 1, 1, -1, 1, -1, -1, -1, 1]])[:, :size]
    return source, context, sign, torch.tensor([[4, 7]]), torch.tensor([-1.0])


def reference(source, context, sign, query, raw):
    def equal_bits(ids):
        return sum(
            int(x == y) << bit for bit, (x, y) in enumerate(combinations(ids, 2))
        )

    records = []
    for order in permutations(range(len(sign)), 3):
        low = equal_bits([query[0], *(source[i] for i in order)])
        high = equal_bits([query[1], *(context[i] for i in order)])
        values = [*(sign[i] for i in order), raw]
        code = sum(int(v == 1) << k for k, v in enumerate(values))
        records.append((low + (high << 6), code))
    return records


def nonzero():
    model = TripletMemory().double()
    with torch.no_grad():
        model.weight.copy_(torch.linspace(-1.5, 2, 12))
        model.values.copy_(torch.linspace(-1, 1, 16).sin())
    return model


class TripletMemoryTest(unittest.TestCase):
    def test_itertools_order_and_bit_positions(self):
        for size, count in ((6, 120), (9, 504)):
            source, context, sign, query, raw = sample(size)
            args = [
                torch.cat((t, other))
                for t, other in zip(
                    (source, context, sign, query, raw),
                    (context, source, -sign, query.flip(1), -raw),
                    strict=True,
                )
            ]
            keys, bins = candidates(*args)
            for tensor in (keys, bins):
                self.assertEqual(tensor.shape, (2, count))
                self.assertEqual(tensor.dtype, torch.long)
            self.assertEqual((keys[0, 0].item(), bins[0, 0].item()), (801, 7))
            for j in range(2):
                expected = reference(*(t[j].tolist() for t in args))
                self.assertEqual(
                    list(zip(keys[j].tolist(), bins[j].tolist())), expected
                )

    def test_equal_initial_attention_and_only_two_parameters(self):
        model = TripletMemory()
        self.assertEqual(set(model.state_dict()), {"weight", "values"})
        self.assertEqual(
            {k: p.numel() for k, p in model.named_parameters()},
            {"weight": 12, "values": 16},
        )
        self.assertTrue(all((p == 0).all() for p in model.parameters()))
        self.assertEqual(model.bits.shape, (4096, 12))
        codes = (model.bits.long() * (1 << torch.arange(12))).sum(1)
        self.assertTrue(torch.equal(codes, torch.arange(4096)))
        out, attention = model(*candidates(*sample()))
        self.assertEqual(out.tolist(), [0.0])
        torch.testing.assert_close(attention, torch.full((1, 120), 1 / 120))
        out.sum().backward()
        self.assertTrue((model.weight.grad == 0).all())
        self.assertGreater(model.values.grad.norm().item(), 0)

    def test_permutation_and_independent_id_renaming(self):
        model = nonzero()
        for n in (6, 9):
            s, c, sign, q, raw = sample(n)
            order = torch.randperm(n, generator=torch.Generator().manual_seed(n))
            inputs = candidates(s, c, sign, q, raw)
            out, attention = model(*inputs)
            moved = candidates(
                7 * s[:, order] - 30,
                -3 * c[:, order],
                sign[:, order],
                torch.tensor([[-2, -21]]),
                raw,
            )
            moved_out, moved_attention = model(*moved)
            torch.testing.assert_close(out, moved_out)
            ix = {key: i for i, key in enumerate(permutations(range(n), 3))}
            remap = [ix[p] for p in permutations(order.tolist(), 3)]
            torch.testing.assert_close(moved_attention, attention[:, remap])
            for a, b in zip(inputs, moved, strict=True):
                self.assertTrue(torch.equal(a[:, remap], b))

    def test_readdress_and_restore(self):
        s, c, sign, q, raw = sample()
        changed = c.clone()
        changed[:, [1, 4]] = changed[:, [4, 1]]
        before = candidates(s, c, sign, q, raw)
        after = candidates(s, changed, sign, q, raw)
        self.assertTrue(torch.equal(before[1], after[1]))
        self.assertTrue(torch.equal(before[0] % 64, after[0] % 64))
        self.assertFalse(torch.equal(before[0], after[0]))
        model = nonzero()
        a = model(*before)[0]
        b = model(*after)[0]
        self.assertFalse(torch.allclose(a, b))
        self.assertTrue(torch.equal(a, model(*candidates(s, c, sign, q, raw))[0]))

    def test_gradient_matches_uncached_dense_evaluation(self):
        model = nonzero()
        args = sample()
        keys, bins = candidates(*args)
        output, attention = model(keys, bins)
        output.sum().backward()
        weight = model.weight.detach().clone().requires_grad_()
        values = model.values.detach().clone().requires_grad_()
        pairs = reference(*(t[0].tolist() for t in args))
        features = torch.tensor(
            [[(k >> b) & 1 for b in range(12)] for k, _ in pairs], dtype=torch.float64
        )
        scores = (features @ weight).exp()
        v = values[[n for _, n in pairs]].tanh()
        avg = scores @ v / scores.sum()
        avg.backward()
        torch.testing.assert_close(output[0], avg)
        torch.testing.assert_close(attention[0], scores / scores.sum())
        for p, expected in ((model.weight, weight), (model.values, values)):
            self.assertGreater(p.grad.norm().item(), 0)
            torch.testing.assert_close(p.grad, expected.grad)

    def test_input_guards(self):
        s, c, sign, q, raw = sample()
        for i, bad in enumerate(
            (s.float(), c[:, :4], sign * 0, q[:, 0], raw * float("nan"))
        ):
            args = list(sample())
            args[i] = bad
            with self.assertRaises(ValueError):
                candidates(*args)
        with self.assertRaises(ValueError):
            candidates(s[:, :5], c[:, :5], sign[:, :5], q, raw)
        keys, bins = candidates(*sample())
        for bad in ((keys - 4096, bins), (keys, bins + 16), (keys, bins.float())):
            with self.assertRaises(ValueError):
                TripletMemory()(*bad)
