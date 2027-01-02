"""Check fixed-prompt writes against the original readers and live hooks."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memofixedmix_layer as layer
import rtm_repair_memotransfercheck_run as transfer
import torch
from rtm_repair_memolearn_tail import Tail
from test_repair_memolearn_tail import Gemma4, Network, Qwen35


class FixedMix(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(832)
        self.ids = torch.randint(11, (5, 4))
        self.key = torch.randn(5, 3, 19)
        self.new = torch.randn_like(self.key)
        self.new[:, 0] = self.key[:, 0]  # only recent and joint evidence can change
        self.trust = torch.tensor(
            [[0.35, 0.10], [0.20, 0.20], [0.10, 0.35], [1, 0], [0, 1]]
        )
        r = transfer.r
        reader = transfer.previous.layer.Reader
        budget = r.size(reader(5, "internal"))
        initial = {p: r.select(5, p, budget, reader) for p in transfer.PATHS}
        weights = {
            path + "_" + name.replace(".", "_"): w.numpy()
            for path, net in initial.items()
            for name, w in net.state_dict().items()
        }
        weights["params"] = np.array([r.size(net) for net in initial.values()])
        self.models, _ = transfer.restore(weights, 5, "cpu")
        self.tail = Tail(Network(Gemma4(3)), [3, 7])
        self.rec = self.tail.collect(self.ids)

    def _measure(self, x, y):
        return layer.measure(self.tail, self.rec, self.models, x, y, self.trust)

    def _original(self, key):
        args = (self.tail, self.rec, key, self.trust)
        full = [transfer.r.read(m, p, *args) for p, m in self.models.items()]
        net = self.models["internal"]
        dropped = net(*args, drop=2)
        joint = key.clone()
        joint[:, :2] = 0
        kept = net(self.tail, self.rec, joint, self.trust)
        logits = [row[0] for row in full] + [self.rec["logits"], dropped[0], kept[0]]
        writes = [row[1] for row in full[:3]] + [dropped[1]]
        return torch.stack(logits, 1), torch.stack(writes, 1)

    def test_two_backbones_and_live_checks(self):
        for block in (Qwen35(), Gemma4(3)):
            self.tail = Tail(Network(block), [3, 7])
            self.rec = self.tail.collect(self.ids)
            saved = {k: x.clone() for k, x in self.rec.items()}
            result = self._measure(self.key, self.new)
            self.assertEqual(
                {k: tuple(v.shape) for k, v in result.items()},
                {
                    "endpoint": (5, 2, 10, 2),
                    "feature": (5, 3, 10, 2),
                    "step": (5, 3, 4, 2),
                    "delta": (5, 3, 5),
                },
            )
            for x in result.values():
                self.assertEqual(x.dtype, torch.float32)
                self.assertFalse(x.requires_grad)
            left, a = self._original(self.key)
            right, b = self._original(self.new)
            torch.testing.assert_close(
                result["endpoint"], torch.stack([left, right], 1)
            )
            h, skip, aux = (self.rec[k] for k in ("h", "skip", "aux"))
            final = self.tail.replay(h, skip, aux)
            for j, w in enumerate((0.25, 0.5, 0.75)):
                mixed = (1 - w) * self.key + w * self.new
                feature, _ = self._original(mixed)
                torch.testing.assert_close(result["feature"][:, j], feature)
                step = (1 - w) * a + w * b
                for k, delta in enumerate(step.unbind(1)):
                    state = (
                        final + delta
                        if k == 1
                        else self.tail.replay(h + delta, skip, aux)
                    )
                    torch.testing.assert_close(
                        result["step"][:, j, k], self.tail.project(state)
                    )
                live = result["delta"][:, j]
                torch.testing.assert_close(live, step[:, 0], atol=1e-8, rtol=1e-6)
                self.assertLessEqual((live / layer.rms(h)).abs().max(), 0.025001)
                logits, _ = self.tail.live(self.ids, live)
                torch.testing.assert_close(logits, result["step"][:, j, 0])
            for k, v in self.rec.items():
                torch.testing.assert_close(v, saved[k], rtol=0, atol=0)

    def test_swap_and_unchanged_values(self):
        result = self._measure(self.key, self.new)
        reverse = self._measure(self.new, self.key)
        for k in result:
            torch.testing.assert_close(result[k], reverse[k].flip(1))
        same = self._measure(self.key, self.key)
        base = same["endpoint"][:, :1]
        torch.testing.assert_close(same["feature"], base.expand(-1, 3, -1, -1))
        torch.testing.assert_close(
            same["step"], base[:, :, [0, 1, 2, 8]].expand(-1, 3, -1, -1)
        )

    def test_separate_mix_sites_and_replay_budget(self):
        with patch.object(self.tail, "replay", wraps=self.tail.replay) as replay:
            result = self._measure(self.key, self.new)
        # One unedited replay, six pre-MLP paths at five keys, and three
        # pre-MLP paths at three interpolated displacements.
        self.assertEqual(
            sum(len(x.args[0]) for x in replay.call_args_list), 5 * (1 + 6 * 5 + 3 * 3)
        )
        step = result["step"][:, 1, 0]
        self.assertGreater((step - result["feature"][:, 1, 0]).abs().max(), 1e-6)
        post = result["endpoint"][:, :, 0].mean(1)
        self.assertGreater((step - post).abs().max(), 1e-7)
        for kind in ("endpoint", "feature"):
            scores = result[kind][:, :, 7]
            torch.testing.assert_close(
                scores, self.rec["logits"][:, None].expand_as(scores), rtol=0, atol=0
            )

    def test_invalid_shapes_dtypes_and_values(self):
        for x in (
            self.key[1:],
            self.key.double(),
            torch.full_like(self.key, torch.nan),
        ):
            with self.assertRaises(ValueError):
                self._measure(self.key, x)
        self.trust[0, 0] = 1.01
        with self.assertRaises(ValueError):
            self._measure(self.key, self.new)
