"""Check native paired-row interventions on small nonlinear CPU blocks."""

import unittest
from types import SimpleNamespace

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    from rtm_repair_memodaytwinnative_layer import native, shift, translate


class ToyBlock:
    def __init__(self, gemma):
        self.mlp = torch.nn.Tanh()
        if gemma:
            self.pre_feedforward_layernorm = torch.nn.Sigmoid()
            self.post_feedforward_layernorm = torch.nn.Softsign()
        else:
            self.post_attention_layernorm = torch.nn.SiLU()

    def __call__(self, x):
        if hasattr(self, "pre_feedforward_layernorm"):
            value = self.mlp(self.pre_feedforward_layernorm(x))
            return x + self.post_feedforward_layernorm(value)
        return x + self.mlp(self.post_attention_layernorm(x))


class ToyModel:
    def __init__(self, block):
        self.block = block
        self.head = torch.nn.Softsign()
        self.truncate = False

    def get_output_embeddings(self):
        return self.head

    def __call__(self, *, input_ids, use_cache, logits_to_keep):
        if use_cache or logits_to_keep != 0:
            raise AssertionError("Expected all hidden rows without caching")
        x = input_ids[..., None] * torch.tensor([0.1, -0.2, 0.3, 0.4])
        h = self.block(x)
        return SimpleNamespace(logits=self.head(h[:, -1:] if self.truncate else h))


@unittest.skipIf(torch is None, "Requires torch")
class TwinNativeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        row = torch.arange(32).view(2, 16)
        self.pos = (row, row % 5)
        ids = torch.arange(1, 193).view(32, 6)
        self.ids = ids.masked_fill(torch.arange(6) > self.pos[1].view(-1, 1), 0)
        self.tokens = torch.tensor([3, 1])

    def test_pre_and_post_only_at_answer_rows(self):
        x = torch.linspace(-2.0, 2.0, 32 * 6 * 4).reshape(32, 6, 4)
        original = x.clone()
        outside = torch.ones_like(self.ids, dtype=torch.bool)
        outside[self.pos] = False
        for gemma in (False, True):
            block = ToyBlock(gemma)
            baseline = block(x)
            for arm in (0, 1):
                for level in (0, 3, 4, 8):
                    with self.subTest(gemma=gemma, arm=arm, level=level):
                        source = x if arm == 0 else baseline
                        left, right = source[self.pos]
                        delta = (level - 4) * (left - right) / 8
                        expected = source.clone()
                        expected[self.pos] += delta
                        if arm == 0:
                            expected = block(expected)
                        with shift(block, gemma, self.pos, arm, level):
                            actual = block(x)
                        torch.testing.assert_close(actual, expected)
                        self.assertTrue(torch.equal(actual[outside], baseline[outside]))
                        self.assertTrue(torch.equal(x, original))
                        self.assertEqual(torch.equal(actual, baseline), level == 4)
                        swapped = tuple(a.flip(0) for a in self.pos)
                        with shift(block, gemma, swapped, arm, 8 - level):
                            self.assertTrue(torch.equal(block(x), actual))
            for positions, arm in ((None, 0), (self.pos, 2)):
                with shift(block, gemma, positions, arm, 8):
                    self.assertTrue(torch.equal(block(x), baseline))

    def test_native_gathers_before_padding_and_removes_hooks(self):
        for gemma in (False, True):
            block = ToyBlock(gemma)
            net = ToyModel(block)
            extra = (net, block, gemma, self.ids, self.pos)
            full = net(input_ids=self.ids, use_cache=False, logits_to_keep=0).logits
            expected = full[self.pos][..., self.tokens]
            padding = full[:, -1, self.tokens].reshape_as(expected)
            self.assertTrue(expected.ne(padding).all())
            for arm in (0, 1):
                actual = native(*extra, arm, 4, self.tokens)
                torch.testing.assert_close(actual, expected)
                changed = native(*extra, arm, 8, self.tokens)
                self.assertFalse(torch.equal(changed, expected))
                net.truncate = True
                with self.assertRaisesRegex(ValueError, "Truncated final hidden"):
                    native(*extra, arm, 8, self.tokens)
                net.truncate = False
                for module in (*vars(block).values(), net.head):
                    self.assertFalse(module._forward_pre_hooks)
                    self.assertFalse(module._forward_hooks)
                unhooked = net(input_ids=self.ids, use_cache=False, logits_to_keep=0)
                self.assertTrue(torch.equal(full, unhooked.logits))

    def test_invalid_pair_or_tick(self):
        with self.assertRaises(ValueError):
            translate(torch.zeros(3, 16, 4), 4)
        for level in (-1, 9):
            with self.assertRaises(ValueError):
                translate(torch.zeros(2, 16, 4), level)
