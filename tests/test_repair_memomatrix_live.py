"""Check native last-token edits and full-vocabulary controls on tiny CPU models."""

import unittest
from types import SimpleNamespace

import numpy as np

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    from rtm_repair_memomatrix_live import collect, general, validate
    from rtm_repair_memomatrix_tail import MultiTail
    from test_repair_memolearn_tail import Gemma4, Network, Qwen35


def _tok(s, *, add_special_tokens):
    assert add_special_tokens
    return SimpleNamespace(input_ids=[0, *map(int, s)])


@unittest.skipIf(torch is None, "Requires PyTorch")
class TestMatrixLive(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(512)
        self.texts = np.array([str(i) for i in range(4, 16)])
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_disordered_repeated_prompts_for_both_destinations(self):
        prompt = torch.tensor([9, 4, 3, 1, 11, 9, 2, 4, 5, 0, 3, 2, 8, 5, 6, 10, 6])
        for block in (Qwen35(), Gemma4(3)):
            net = Network(block)
            if isinstance(block, Gemma4):
                net.keep = 1
            tail = MultiTail(net, [1, 2, 3, 4])
            rec, lines = collect(tail, _tok, self.texts, "cpu")
            self.assertEqual(lines[0], [0, 4])
            self.assertEqual(lines[-1], [0, 1, 5])
            for i, line in enumerate(lines):
                one = tail.collect(torch.tensor([line]))
                torch.testing.assert_close(one["logits"][0], rec["logits"][i])
            delta = torch.randn(len(prompt), tail.width)
            h = rec["h"][prompt] + delta
            pred = tail.project(tail.replay(h, rec["skip"][prompt], rec["aux"][prompt]))
            ext = tail.external(rec["final"][prompt], delta)
            for external, prediction in enumerate((pred, ext)):
                y, norm = validate(
                    tail, lines, prompt, delta, prediction, bool(external)
                )
                np.testing.assert_allclose(y, prediction.numpy(), atol=1e-5)
                np.testing.assert_allclose(norm, delta.norm(dim=-1).numpy(), atol=1e-5)

    def test_general_against_native_vocabulary(self):
        texts = self.texts.tolist() * 10
        tail = MultiTail(Network(Gemma4(3), keyword=True), [1, 2, 3, 4])
        initial, _ = collect(tail, _tok, texts, "cpu")
        delta = torch.randn_like(initial["h"])
        control = general(tail, _tok, texts, "cpu", initial, delta)
        self.assertEqual(control.shape, (120, 4))
        self.assertEqual(control.dtype, np.float64)
        np.testing.assert_array_equal(control[:, 0], 0)
        for i in (0, 17, 62, 119):
            tokens = torch.tensor([[0, *map(int, texts[i])]])

            def forward(tokens):
                out = tail.net(input_ids=tokens, use_cache=False, logits_to_keep=1)
                return out.logits[0, -1].double().log_softmax(-1)

            def edit(module, args, step=delta[i]):
                h = args[0].clone()
                h[:, -1] += step
                return (h,)

            a = forward(tokens)
            with tail.block.mlp.register_forward_pre_hook(edit):
                b = forward(tokens)
            kl = (a.exp() * (a - b)).sum()
            np.testing.assert_allclose(
                control[i, 1:],
                [kl.item(), a.argmax().item(), b.argmax().item()],
                atol=1e-6,
            )

    def test_bad_offsets_and_replay_mismatch(self):
        tail = MultiTail(Network(Qwen35()), [1, 2, 3, 4])
        rec, lines = collect(tail, _tok, self.texts, "cpu")
        delta = torch.zeros(1, tail.width)
        y = rec["logits"][:1]
        for index, expected in ((-1, y), (12, y), (0, y + 0.005), (0, y + torch.nan)):
            with self.assertRaises(ValueError):
                validate(tail, lines, torch.tensor([index]), delta, expected)
