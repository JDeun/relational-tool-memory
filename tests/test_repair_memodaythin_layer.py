"""CPU-only tests for the two-address write and frozen intermediate readout."""

import unittest
from types import SimpleNamespace

import numpy as np
import rtm_repair_memodaythin_layer as layer
import torch
from torch import nn


class Tokenizer:
    def __init__(self):
        self.vocabulary = {"C": 2, "D": 3}

    def __call__(self, text, add_special_tokens=False):
        tokens = [1] if add_special_tokens else []
        tokens.extend(
            self.vocabulary.setdefault(s, len(self.vocabulary) + 2) for s in text
        )
        return SimpleNamespace(input_ids=tokens)

    def decode(self, ids):
        inv = {v: k for k, v in self.vocabulary.items()}
        return "".join(inv[i] for i in ids if i != 1)


class CausalBlock(nn.Module):
    """An earlier token affects later states, while right padding has no effect."""

    def __init__(self, index):
        super().__init__()
        self.index = index
        self.calls = 0
        self.fail = False

    def forward(self, hidden_states):
        self.calls += 1
        self.seen = hidden_states.detach().clone()
        if self.fail:
            raise RuntimeError("synthetic block error")
        return hidden_states + hidden_states.cumsum(1) * ((self.index + 1) / 64)


class Net(nn.Module):
    def __init__(self, n=7, keyword=False):
        super().__init__()
        self.keyword = keyword
        table = torch.arange(256 * 4, dtype=torch.float32).reshape(256, 4).sin()
        table[2] = torch.tensor([1.0, 2.0, 3.0, 4.0])
        table[3] = torch.tensor([5.0, 0.0, -1.0, 2.0])
        self.table = nn.Embedding.from_pretrained(table, freeze=True)
        self.blocks = nn.ModuleList([CausalBlock(i) for i in range(n)])
        self.model = SimpleNamespace(
            language_model=SimpleNamespace(embed_tokens=self.table, layers=self.blocks)
        )

    def forward(self, *, input_ids, use_cache, logits_to_keep):
        self.ids = input_ids.clone()
        h = self.table(input_ids)
        for i, block in enumerate(self.blocks):
            if i == getattr(
                self.model.language_model, "first_kv_shared_layer_idx", None
            ):
                h = h[:, -logits_to_keep:]
            h = block(hidden_states=h) if self.keyword else block(h)
        return h


def candidate(lines, net, p=None):
    """Run each unpadded row separately, replacing only the middle last states."""
    table = net.table.weight.numpy()
    states = [table[ids].copy() for ids in lines]
    for i in range((3 * len(net.blocks)) // 4):
        if i == len(net.blocks) // 2 and p is not None:
            last = (1 - p) * states[0][-1] + p * states[1][-1]
            for x in states:
                x[-1] = last
        states = [x + np.cumsum(x, axis=0) * ((i + 1) / 64) for x in states]
    return np.stack([x[-1] for x in states])


class ThinLayerTest(unittest.TestCase):
    def test_shared_kv_keeps_each_real_endpoint(self):
        import rtm_repair_memodaythin_layer as live

        net = Net()
        net.model.language_model.first_kv_shared_layer_idx = 4
        lines = [[1, 2], [3, 4, 5, 6]]
        h, _, _ = live.early(net, lines, "cpu", probability=0.7)
        np.testing.assert_allclose(
            h.detach().numpy(), candidate(lines, net, 0.7), atol=2e-5
        )

    def setUp(self):
        self.tok = Tokenizer()
        self.obs = {"symbols": np.tile(["C", "D"], (32, 1))}
        self.ep = {
            "choice": np.repeat([0, 1], 32),
            "weight": np.repeat([0.875, 0.75], 32),
        }
        self.net = Net()
        self.lines = [[7, 5, 2, 6], [9, 3]]

    def write(self, kind=3, flip=None):
        return layer.remember(
            SimpleNamespace(net=self.net), self.tok, self.obs, self.ep, 4, kind, flip
        )

    def assert_clean(self, net):
        for block in net.blocks:
            self.assertFalse(block._forward_pre_hooks)
            self.assertFalse(block._forward_hooks)

    def test_internal_memory_is_detached_and_address_local(self):
        original = self.write()
        self.assertFalse(original.state.requires_grad)
        self.assertEqual(original.state.shape, (4, 4))
        self.assertEqual(list(original.parameters()), [])
        for binding, expected in (
            (original, [0.125, 0.75]),
            (self.write(flip=4), [0.875, 0.75]),
            (self.write(flip=36), [0.125, 0.25]),
            (self.write(kind=4), [0, 1]),
            (self.write(kind=5), [0.5, 0.5]),
        ):
            np.testing.assert_allclose([binding(i).item() for i in (0, 1)], expected)
        self.ep["choice"][:] ^= 1
        self.ep["weight"][:] = 0
        self.assertEqual(original(0).item(), 0.125)
        self.assertEqual(original(1).item(), 0.75)
        with self.assertRaises(ValueError):
            original(2)

    def test_middle_fusion_depth_padding_and_external_equivalence(self):
        for keyword in (False, True):
            with self.subTest(keyword=keyword):
                self.net = Net(keyword=keyword)
                self.assertEqual(layer.depth(self.net), (7, 3, 5))
                binding = self.write()
                out, p, tokens = layer.early(
                    self.net, self.lines, "cpu", binding=binding, task=1
                )
                self.assertEqual(p.item(), 0.75)
                self.assertEqual(tokens, 8)
                self.assertEqual(self.net.ids.tolist(), [[7, 5, 2, 6], [9, 3, 3, 3]])
                self.assertEqual(
                    [b.calls for b in self.net.blocks], [1, 1, 1, 1, 1, 0, 0]
                )
                before = self.net.blocks[2].seen
                before = before + before.cumsum(1) * (3 / 64)
                expected = before.clone()
                expected[[0, 1], [3, 1]] = before[0, 3] * 0.25 + before[1, 1] * 0.75
                torch.testing.assert_close(self.net.blocks[3].seen, expected)
                np.testing.assert_allclose(
                    out.numpy(), candidate(self.lines, self.net, 0.75), atol=2e-6
                )
                self.assert_clean(self.net)
                external = layer.early(self.net, self.lines, "cpu", probability=0.75)[0]
                torch.testing.assert_close(out, external)
                plain, routed, _ = layer.early(self.net, self.lines, "cpu")
                self.assertIsNone(routed)
                np.testing.assert_allclose(
                    plain.numpy(), candidate(self.lines, self.net), atol=2e-6
                )
                self.assertFalse(torch.equal(out, plain))
                self.assert_clean(self.net)

    def test_flip_other_preserves_answer_and_restore_replays(self):
        def read(flip):
            binding = self.write(flip=flip)
            return layer.early(self.net, self.lines, "cpu", binding=binding, task=0)[0]

        first = read(None)
        self.assertFalse(torch.equal(first, read(4)))
        torch.testing.assert_close(first, read(36), atol=0, rtol=0)
        torch.testing.assert_close(first, read(None), atol=0, rtol=0)
        self.assert_clean(self.net)

    def test_internal_read_rejects_external_bit_and_invalid_batches(self):
        binding = self.write()
        with self.assertRaises(ValueError):
            layer.early(
                self.net, self.lines, "cpu", binding=binding, task=0, probability=0.0
            )
        for rows in ([], [[]], [[2]], [[2], [3], [4]]):
            with self.assertRaises(ValueError):
                layer.early(self.net, rows, "cpu", binding=binding, task=0)
        with self.assertRaises(ValueError):
            layer.depth(Net(n=3))
        self.assert_clean(self.net)

    def test_hooks_removed_on_forward_and_read_failures(self):
        self.net.blocks[4].fail = True
        with self.assertRaisesRegex(RuntimeError, "synthetic"):
            layer.early(self.net, self.lines, "cpu", probability=0.5)
        self.assert_clean(self.net)
        self.net.blocks[4].fail = False
        with self.assertRaises(ValueError):
            layer.early(self.net, self.lines, "cpu", binding=self.write(), task=9)
        self.assert_clean(self.net)
        self.net(input_ids=torch.tensor([[2, 3]]), use_cache=False, logits_to_keep=1)
        self.assertEqual(self.net.blocks[-1].calls, 1)

    def test_ridge_matches_primal_normal_equations_and_reader(self):
        rng = np.random.default_rng(596)
        truth = np.tile([[0, 0], [1, 1], [0, 1], [1, 0]], (64, 1, 1))
        x = rng.normal(size=(64, 4, 2, 7))
        x[..., 0] += 2 * truth - 1
        x[1::2, ..., 0] *= -1
        x[..., 3] = 9
        info = layer.fit(x, truth)
        reader = layer.Reader(info, "cpu")
        for lang in (0, 1):
            rows = x[lang::2].reshape(-1, 7)
            y = (2 * truth[lang::2] - 1).ravel()
            sd = rows.std(0)
            sd[3] = 1
            z = (rows - rows.mean(0)) / sd
            coeff = np.linalg.solve(z.T @ z + 0.7 * np.eye(7), z.T @ y)
            np.testing.assert_allclose(info["coef"][lang], coeff, atol=1e-11)
            np.testing.assert_allclose(info["scale"][lang], sd)
            observed = reader(torch.tensor(rows, dtype=torch.float32), lang)
            np.testing.assert_allclose(observed.numpy(), z @ coeff, atol=1e-6)
        self.assertGreater(info["coef"][0, 0], 0)
        self.assertLess(info["coef"][1, 0], 0)
        with self.assertRaises(ValueError):
            layer.fit(x, np.zeros_like(truth))

    def test_calibrate_reads_only_old_examples_with_matching_language(self):
        labels = np.tile([[1, 0], [0, 1], [0, 0], [1, 1]], (64, 1, 1))
        reports = np.where(labels == 1, "ready", "pending")
        questions = np.array(["Done?" if i % 2 == 0 else "완료?" for i in range(64)])
        old = {
            "trainQuestions": questions,
            "trainReports": reports,
            "trainTruth": labels,
        }
        result = layer.calibrate(SimpleNamespace(net=self.net), self.tok, old, "cpu")
        self.assertEqual(result["trainHidden"].shape, (64, 4, 2, 4))
        self.assertEqual(self.net.blocks[0].calls, 32)
        self.assertEqual(self.net.blocks[5].calls, 0)
        for i, j, b in ((0, 0, 0), (1, 0, 1), (63, 3, 0)):
            ids = layer.prompt(self.tok, i, questions[i], reports[i, j, b])
            self.assertEqual(ids[0], 1)
            self.assertIn("보고:" if i % 2 else "Report:", self.tok.decode(ids))
            expected = candidate([ids], self.net)[0]
            np.testing.assert_allclose(
                result["trainHidden"][i, j, b], expected, atol=1e-5
            )
        self.assert_clean(self.net)
