"""Synthetic receipt and symmetry tests for the eight-policy memory."""

import unittest

import numpy as np
import torch
from rtm_repair_memodaycohort_layer import Memory, make_state

eq = np.testing.assert_array_equal
close = torch.testing.assert_close


def records():
    history = np.tile([[4, 5, 4], [7, 0, 0]], (8, 1, 1))
    changed = np.arange(8) % 2
    actions = np.array([2, 5, 2])
    observed = np.array([[2, 3, 3], [1, 0, 1], [4, 6, 4]])
    return history, changed, actions, observed


class StateTest(unittest.TestCase):
    def test_repeated_and_empty_probes(self):
        history, changed, actions, observed = records()
        for t in range(4):
            state = make_state(history, changed, actions[:t], observed[:t])
            self.assertEqual(state.dtype, np.float32)
            self.assertEqual(state.shape, (8, 5))
            eq(state[:, :2], np.tile([-1, 1], (8, 1)))
            eq(state[:, 2], changed)
            counts = np.zeros((8, 2), dtype=np.float32)
            for index, sign in zip(actions[:t], [1, -1, -1][:t], strict=True):
                counts[index] += (1, sign)
            eq(state[:, 3:], counts / 3)

    def test_batches_and_restoring_a_record(self):
        inputs = [np.broadcast_to(x, (2, 4, *x.shape)).copy() for x in records()]
        state = make_state(*inputs)
        self.assertEqual(state.shape, (2, 4, 8, 5))
        eq(state[1, 2], make_state(*records()))
        inputs[-1][1, 2, 2, 2] = 6
        updated = make_state(*inputs)
        eq(np.argwhere(state != updated), [[1, 2, 2, 4]])
        self.assertAlmostEqual(updated[1, 2, 2, 4], 2 / 3)
        inputs[-1][1, 2, 2, 2] = 4
        eq(make_state(*inputs), state)

    def test_invalid_receipts_and_batches(self):
        for field, index, value in (
            (0, (0, 0, 0), 5),
            (0, (1, 1, 2), 2),
            (1, 3, 2),
            (2, 0, -1),
            (2, 0, 8),
            (3, (0, 1), 8),
            (3, (0, 2), 0),
        ):
            args = records()
            args[field][index] = value
            with self.subTest(field=field, index=index), self.assertRaises(ValueError):
                make_state(*args)
        history, changed, actions, observed = records()
        for args in (
            (history[:7], changed, actions, observed),
            (history, changed[None], actions, observed),
            (history, changed, actions.astype(float), observed),
            (history, changed, actions, observed[:2]),
            (history, changed, np.zeros(4, dtype=int), np.zeros((4, 3), dtype=int)),
        ):
            with self.assertRaises(ValueError):
                make_state(*args)


class MemoryTest(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(487)
            self.module = Memory().double().eval()
            self.x = torch.randn(2, 3, 8, 5, dtype=torch.float64)

    @torch.no_grad()
    def test_independent_sign_changes_and_permutation(self):
        permutation = [1, 7, 3, 4, 6, 2, 5, 0]
        signs = torch.ones_like(self.x[..., 0])
        signs[0, :, [0, 2]] = -1
        signs[1, 2, 7] = -1
        inverted = self.x.clone()
        inverted[..., [0, 1, 4]] *= signs[..., None]
        for mode in ("full", "off", "shuffled"):
            with self.subTest(mode=mode):
                y = self.module(self.x, mode)
                self.assertEqual(y.shape, (2, 3, 8))
                close(self.module(inverted, mode), signs * y, rtol=0, atol=0)
                close(
                    self.module(self.x[..., permutation, :], mode),
                    y[..., permutation],
                    rtol=0,
                    atol=1e-13,
                )

    @torch.no_grad()
    def test_literal_seven_peer_mean_and_shuffle_axis(self):
        self.assertEqual(sum(p.numel() for p in self.module.parameters()), 3361)
        x = self.x
        positive = self.module.encoder(x)
        negative = self.module.encoder(x * x.new_tensor([-1, -1, 1, 1, -1]))
        message = (positive + negative) / 2
        mean = torch.stack(
            [
                message[..., [j for j in range(8) if j != i], :].mean(-2)
                for i in range(8)
            ],
            dim=-2,
        )
        for mode, peers in (
            ("full", mean),
            ("off", torch.zeros_like(mean)),
            ("shuffled", mean[:, [2, 0, 1]]),
        ):
            a = self.module.decoder(torch.cat((positive, peers), dim=-1))
            b = self.module.decoder(torch.cat((negative, peers), dim=-1))
            close(self.module(x, mode), (a - b).squeeze(-1), rtol=0, atol=1e-13)

    @torch.no_grad()
    def test_off_and_shuffled_isolation(self):
        altered = self.x.clone()
        altered[0, 1, 3] *= 100
        off = self.module(self.x, "off")
        off_changed = self.module(altered, "off")
        eq((off_changed != off).nonzero().numpy(), [[0, 1, 3]])
        shuffled = self.module(self.x, "shuffled")
        diff = self.module(altered, "shuffled") - shuffled
        close(diff[1], torch.zeros_like(diff[1]), rtol=0, atol=0)
        close(diff[0, 0], torch.zeros(8, dtype=diff.dtype), rtol=0, atol=0)
        self.assertEqual(diff[0, 2, 3].item(), 0)
        self.assertGreater(diff[0, 2].abs().sum().item(), 0)

    @torch.no_grad()
    def test_restore_and_single_group(self):
        inputs = records()
        state = torch.from_numpy(make_state(*inputs)).double()
        original = self.module(state)
        self.assertEqual(original.shape, (8,))
        close(self.module(state, "shuffled"), original, rtol=0, atol=0)
        inputs[-1][0, 2] = 2
        modified = self.module(torch.from_numpy(make_state(*inputs)).double())
        self.assertFalse(torch.equal(original, modified))
        inputs[-1][0, 2] = 3
        restored = self.module(torch.from_numpy(make_state(*inputs)).double())
        close(restored, original, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            self.module(state, "unknown")
        with self.assertRaises(ValueError):
            self.module(state[:7])
