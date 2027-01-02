"""Synthetic regressions for the intent interaction and paired training loss."""

import io
import unittest

import numpy as np
import rtm_repair_guard_fit as guard
import torch
from torch import nn

DIM = 8
SEED = 231


class SyntheticSlot:
    """A differentiable two-order readout with a known unmodified margin."""

    def __init__(self, raw):
        self.raw = raw
        self.x = torch.zeros(len(raw), 2, DIM)
        self.x[..., 0] = 1
        self.norm = self.x.norm(dim=-1)
        self.order = torch.tensor([1.0, -1.0])

    def read(self, x):
        first = self.raw[:, None] * self.order + 5 * (x - self.x).sum(-1)
        return x, torch.stack((first, torch.zeros_like(first)), -1)


class GuardFitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.features = torch.ones(96, 2, 6, dtype=torch.double)
        cls.raw = torch.linspace(-0.1, 0.1, 96, dtype=torch.double)
        cls.raw[48:] = 2.5
        cls.scores = torch.repeat_interleave(torch.tensor([1.5, -1.5]), 48)
        cls.v = {
            "part": np.array([[0.25, 0.5], [-0.25, -0.5]]),
            "reverse": np.array([1, 0]),
        }
        cls.z = {
            "row": np.repeat(np.arange(1024) % 48, 4)[None],
            "ids": np.tile([[0, 0], [0, 1], [1, 0], [1, 1]], (1, 1024, 1)),
            "target": np.tile([0.875, 0.875, 0.125, 0.125], (1, 1024)),
        }
        cls.calls = []

        def read(idx):
            cls.calls.append(idx.copy())
            return SyntheticSlot(cls.raw[idx])

        cls.args = (SEED, read, cls.features, cls.raw, cls.scores, cls.v, cls.z, 0, DIM)
        with torch.random.fork_rng(devices=[]):
            cls.matrix, cls.heads, cls.record, _ = guard.fit(*cls.args)
            _, _, cls.repeat, _ = guard.fit(*cls.args)

    def test_mask_broadcast_clipping_and_zero_interaction(self):
        parts = torch.from_numpy(self.v["part"][self.z["ids"][0, :4]])
        base = torch.tensor(0.5, dtype=torch.double)
        expected = torch.tensor(
            [
                [0.75] * 6 + [0, 0.5],
                [0] * 6 + [0.75, 0.5],
                [0] * 6 + [-0.75, 0.5],
                [-0.75] * 6 + [0, 0.5],
            ]
        )
        for score in (0.0, -3.0, torch.tensor([0.25, -0.5, 0, 2.0])):
            x = guard.encode(self.features[0], parts, base, score)
            self.assertEqual(x.shape, (4, 16))
            factor = torch.as_tensor(score).clip(-1, 1)[..., None]
            torch.testing.assert_close(x[:, :8], expected)
            torch.testing.assert_close(x[:, 8:], expected * factor)
        zero = guard.encode(self.features[0], parts, base, 0)
        torch.testing.assert_close(zero @ self.matrix, expected @ self.matrix[:8])
        flip = guard.encode(self.features[0], parts, base, -1)
        torch.testing.assert_close(
            flip @ self.matrix, expected @ (self.matrix[:8] - self.matrix[8:])
        )

    def test_indices_determinism_and_reloading(self):
        self.assertEqual(len(self.calls), 256)
        blocks = self.z["row"].reshape(128, 32)
        expected = np.concatenate((blocks, blocks + 48), axis=1)
        np.testing.assert_array_equal(self.calls, np.tile(expected, (2, 1)))
        for key, x in self.record.items():
            self.assertTrue(np.isfinite(x).all())
            np.testing.assert_array_equal(x, self.repeat[key])
        with io.BytesIO() as buffer, torch.random.fork_rng(devices=[]):
            np.savez(buffer, **{k: v[None] for k, v in self.record.items()})
            buffer.seek(0)
            with np.load(buffer, allow_pickle=False) as saved:
                matrix, heads = guard.prev.loaded(saved, 0)
        self.assertEqual(matrix.shape, (16, DIM))
        self.assertTrue(torch.equal(matrix, self.matrix))
        self.assertLessEqual(
            sum(p.numel() for p in heads[1].parameters()), matrix.numel()
        )
        x = torch.linspace(-1, 1, 80).reshape(5, 16)
        for a, b in zip(self.heads, heads, strict=True):
            self.assertTrue(
                torch.equal(
                    guard.direct(a, x, self.raw[:5]),
                    b(x).flatten().double() + self.raw[:5],
                )
            )

    def test_first_update_and_loss_components(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(SEED)
            matrix = torch.randn(16, DIM) * 0.01
            width = (16 * DIM - 1) // 18
            linear = nn.Linear(16, 1)
            tanh = nn.Sequential(nn.Linear(16, width), nn.Tanh(), nn.Linear(width, 1))
        raw = self.raw[self.calls[0]]
        x = torch.zeros(64, 8)
        x[::4, :6], x[3::4, :6] = 0.75, -0.75
        x[1::4, 6], x[2::4, 6] = 0.75, -0.75
        x[:, 7] = raw
        tx = torch.cat([x, torch.cat((x[:32], -x[32:]))], 1)
        # This synthetic readout adds 5 times the write, whose scale is 0.1.
        delta = tx @ matrix
        self.assertLess(delta.norm(dim=-1).max().item(), 1)
        margins = np.stack(
            [
                raw.numpy() + 0.5 * delta.numpy().sum(-1),
                raw.numpy() + linear(tx).detach().numpy().ravel(),
                raw.numpy() + tanh(tx).detach().numpy().ravel(),
            ]
        )
        a = margins[:, :32]
        bce = np.logaddexp(0, a) - self.z["target"][0, :32] * a
        pairs = a.reshape(3, 8, 4)
        even = (pairs[..., :2] + pairs[..., 3:1:-1]) / 2
        action = bce.mean(-1) + 0.5 * np.square(even).mean((1, 2))
        d = np.abs(margins[:, 32:] - raw.numpy()[32:])
        literal = np.where(d < 1, 0.5 * d**2, d - 0.5).mean(-1)
        for key, expected in (("actionLoss", action), ("literalLoss", literal)):
            self.assertEqual(self.record[key].shape, (128, 3))
            np.testing.assert_allclose(self.record[key][0], expected, atol=1e-7, rtol=0)
        np.testing.assert_array_equal(
            self.record["loss"],
            self.record["actionLoss"] + 0.5 * self.record["literalLoss"],
        )
        self.assertTrue(
            (self.record["loss"][-8:].mean(0) < self.record["loss"][:8].mean(0)).all()
        )

    def test_learns_the_four_action_signs(self):
        parts = torch.from_numpy(self.v["part"][self.z["ids"][0, :4]])
        raw = self.raw[:1].expand(4)
        x = guard.encode(self.features[0], parts, raw, 1.0)
        slot = SyntheticSlot(raw)
        _, logits = slot.read(guard.old.write(slot, guard.old.bounded(x @ self.matrix)))
        answers = [
            guard.old.balance(logits),
            *(guard.direct(h, x, raw) for h in self.heads),
        ]
        for margin in answers:
            np.testing.assert_array_equal(
                margin.detach().sign().numpy(), [1, 1, -1, -1]
            )

    def test_invalid_inputs_fail_before_read(self):
        bad = self.scores.clone()
        bad[-1] = float("nan")
        wrong = {**self.z, "row": self.z["row"] + 48}
        for i, arg in ((4, bad), (6, wrong), (3, self.raw[:-1])):
            args = list(self.args)
            args[i] = arg
            args[1] = lambda _: self.fail("Invalid input reached the reader")
            with torch.random.fork_rng(devices=[]), self.assertRaises(ValueError):
                guard.fit(*args)


if __name__ == "__main__":
    unittest.main()
