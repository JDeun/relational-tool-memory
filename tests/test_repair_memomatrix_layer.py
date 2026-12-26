"""Synthetic receipt, ablation and gradient checks for the four-way matrix adapter."""

import unittest
from copy import deepcopy
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    import rtm_repair_memomatrix_layer as layer
    from rtm_repair_memomatrix_tail import MultiTail
    from test_repair_memolearn_tail import Gemma4, Network, Qwen35


@unittest.skipIf(torch is None, "Requires PyTorch")
class TestMatrixLayer(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(346)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        # The four suppliers always disagree on a given item. Account history
        # follows supplier zero except for one item, enough to break symmetry.
        self.row = torch.arange(8)
        a = (self.row[:, None, None] + torch.arange(4)[None, :, None] + self.row) % 4
        h = a[:, 0].clone()
        h[:, 5] = a[:, 2, 5]
        self.data = layer.dataset({"a": a, "h": h}, "cpu", train=False)
        self.probe = self.row % 2
        self.item = 2 + self.row % 6
        self.answer = a[self.row, 0, self.probe] + 1
        self.args = self.inputs(self.answer)
        self.memory = layer.Memory()
        with torch.no_grad():
            self.memory.match.copy_(0.35 * torch.eye(4))
            self.memory.observe.copy_(2 * torch.eye(4))
            for parameter in self.memory.decay.parameters():
                parameter.zero_()

    def inputs(self, answer, probe=None):
        return layer.inputs(
            self.data,
            self.row,
            self.probe if probe is None else probe,
            answer,
            self.item,
        )

    def test_supplier_order_and_no_receipt(self):
        code, trace = self.memory(*self.args)
        order = torch.tensor([3, 0, 2, 1])
        swapped, other = self.memory(self.args[0][:, order], *self.args[1:])
        torch.testing.assert_close(code, swapped)
        torch.testing.assert_close(other[:, 1:5], trace[:, 1:5][:, order])
        torch.testing.assert_close(other[:, 5:9], trace[:, 5:9][:, order])
        torch.testing.assert_close(other[:, 9:], trace[:, 9:])
        torch.testing.assert_close(other[:, 0], trace[:, 0])

        empty = torch.zeros_like(self.answer)
        first, a = self.memory(*self.inputs(empty))
        second, b = self.memory(*self.inputs(empty, 1 - self.probe))
        torch.testing.assert_close(first, second, atol=0, rtol=0)
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        torch.testing.assert_close(a[:, 0], torch.ones(8))
        torch.testing.assert_close(a[:, 1:5], a[:, 5:9])
        torch.testing.assert_close(a[:, 9:], torch.zeros(8, 3))

    def test_stale_receipt_then_replacement_restores_live_prediction(self):
        net = layer.Adapter(5)
        net.memory = self.memory
        tail = MultiTail(Network(Qwen35()), [1, 2, 3, 4])
        x = torch.stack([self.row, self.row + 1], dim=1)
        rec = tail.collect(x)
        stale = self.answer % 4 + 1

        def run(branch):
            logits, delta, trace = layer.response(
                net, tail, rec, self.inputs(branch), "internal"
            )
            live, _ = tail.live(x, delta)
            torch.testing.assert_close(live, logits)
            return live, trace

        good, trace = run(self.answer)
        wrong, bad = run(stale)
        restored, again = run(self.answer.clone())
        self.assertGreater((good - wrong).abs().max().item(), 1e-7)
        self.assertTrue((bad[:, 10] > trace[:, 10]).all())
        torch.testing.assert_close(trace[:, 11], torch.ones(8))
        torch.testing.assert_close(bad[:, 11], torch.zeros(8))
        torch.testing.assert_close(again, trace, atol=0, rtol=0)
        torch.testing.assert_close(good, restored, atol=0, rtol=0)

    def test_ablate_only_requested_read_and_fix_decay(self):
        snapshots = {}
        traces = {}
        for mode in ("joint", "noEpisode", "noRelation", "fixed"):

            def record(_, args, key=mode):
                snapshots[key] = args[0].detach().clone()

            with self.memory.encode.register_forward_pre_hook(record):
                _, traces[mode] = self.memory(*self.args, mode=mode)
        base = snapshots["joint"]
        self.assertTrue((base[:, :, :3].sum(1) > 0).all())
        for mode, columns in (("noEpisode", slice(0, 1)), ("noRelation", slice(1, 3))):
            expected = base.clone()
            expected[..., columns] = 0
            torch.testing.assert_close(snapshots[mode], expected)
            torch.testing.assert_close(traces[mode], traces["joint"])
        torch.testing.assert_close(traces["joint"][:, 0], torch.full((8,), 0.5))
        torch.testing.assert_close(traces["fixed"][:, 0], torch.ones(8))
        torch.testing.assert_close(snapshots["fixed"][..., :2], base[..., :2])
        self.assertFalse(torch.allclose(snapshots["fixed"][..., 2], base[..., 2]))
        with self.assertRaises(ValueError):
            self.memory(*self.args, mode="unknown")

    def test_frozen_backbones_and_matching_trainable_parameters(self):
        tokens = torch.stack([self.row, self.row + 1], dim=1)
        for block in (Qwen35(), Gemma4(3)):
            tail = MultiTail(Network(block, keyword=True), [1, 2, 3, 4])
            rec = tail.collect(tokens)
            adapter = layer.Adapter(tail.width)
            with torch.no_grad():
                adapter.memory.match.copy_(self.memory.match)
                adapter.memory.observe.copy_(self.memory.observe)
            external = deepcopy(adapter)
            direct = layer.Direct()
            direct.memory.load_state_dict(adapter.memory.state_dict())
            counts = []
            traces = []
            for path, model in zip(
                layer.PATHS, (adapter, external, direct), strict=True
            ):
                logits, delta, trace = layer.response(model, tail, rec, self.args, path)
                traces.append(trace)
                self.assertEqual(logits.shape, (8, 4))
                if path == "direct":
                    self.assertIsNone(delta)
                else:
                    counts.append(
                        sum(p.numel() for p in model.parameters() if p.requires_grad)
                    )
                    live = tail.live if path == "internal" else tail.live_external
                    torch.testing.assert_close(live(tokens, delta)[0], logits)
                loss = torch.nn.functional.cross_entropy(logits, self.row % 4)
                loss.backward()
                for name, parameter in model.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                    self.assertGreater(parameter.grad.norm().item(), 0, name)
                self.assertTrue(all(p.grad is None for p in tail.net.parameters()))
            self.assertEqual(counts[0], counts[1])
            torch.testing.assert_close(traces[0], traces[1])
            torch.testing.assert_close(traces[0], traces[2])

    def test_training_from_zero_compatibility_activates_decay(self):
        tail = MultiTail(Network(Qwen35()), [1, 2, 3, 4])
        rec = tail.collect(torch.arange(24).reshape(12, 2) % 10)
        a, h = self.data
        data = layer.dataset(
            {
                "trainA": a.argmax(-1),
                "trainH": h.argmax(-1),
                "trainY": a[:, 1].argmax(-1),
            },
            "cpu",
            train=True,
        )
        with patch.object(layer, "STEPS", 3), patch.object(layer, "BATCH", 24):
            for path in layer.PATHS:
                model, loss = layer.fit(path, tail, rec, data)
                self.assertTrue(torch.isfinite(loss).all())
                self.assertGreater(model.memory.match.norm().item(), 0)
                self.assertGreater(model.memory.observe.norm().item(), 0)
                self.assertGreater(model.memory.decay[-1].bias.grad.norm().item(), 0)
                self.assertTrue(all(p.grad is None for p in tail.net.parameters()))
