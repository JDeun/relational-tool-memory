"""Synthetic support records and isolated replacement checks for case memory."""

import unittest

import numpy as np
import torch
from rtm_repair_casewrite_layer import CaseMemory


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def fixture():
    rng = np.random.default_rng(7051)
    index = np.array(list(np.ndindex(8, 2, 2, 2)))
    signs = np.where(index[:, 2] == index[:, 3], 1, -1)
    keys = rng.normal(size=(64, 15)).astype(np.float32)
    states = rng.normal(size=(64, 2, 15)).astype(np.float32)
    return keys, states, index, signs


class CaseLayer(unittest.TestCase):
    def setUp(self):
        self.support = fixture()
        self.memory = CaseMemory(*self.support)
        random = torch.Generator().manual_seed(53214)
        self.keys = torch.randn(16, 15, generator=random)
        self.states = torch.randn(16, 2, 15, generator=random)
        self.groups = torch.arange(8).repeat_interleave(2)
        self.languages = torch.arange(2).repeat(8)
        self.args = self.keys, self.states, self.groups, self.languages

    def test_reference_and_modes(self):
        keys, states, index, signs = self.support
        keys, states = unit(keys.astype(float)), unit(states.astype(float))
        axes = []
        for g in range(8):
            other = index[:, 0] != g
            axes.append(
                unit(
                    np.mean(
                        (states[other, 0] - states[other, 1]) * signs[other, None],
                        axis=0,
                    )
                )
            )
        np.testing.assert_allclose(self.memory.axis.numpy(), axes, atol=1e-14, rtol=0)
        expected = []
        for key, g, l in zip(
            self.keys.double().numpy(),
            self.groups.tolist(),
            self.languages.tolist(),
            strict=True,
        ):
            mask = (index[:, 0] == g) & (index[:, 1] == l)
            a, b = (keys[mask & (signs == s)].mean(0) for s in (1, -1))
            d = a - b
            score = 2 * ((unit(key) - b) @ d) / (d @ d) - 1
            expected.append(np.clip(score, -1, 1))
        current, score = self.memory(*self.args, "write")
        self.assertEqual(score.dtype, torch.float64)
        self.assertEqual(current.dtype, self.states.dtype)
        np.testing.assert_allclose(score.numpy(), expected, atol=1e-14, rtol=0)
        direction = np.asarray(axes)[self.groups.numpy()]
        step = (
            0.02
            * np.array(expected)[:, None, None]
            * np.stack([direction, -direction], 1)
        )
        x = self.states.double().numpy()
        target = x + np.linalg.norm(x, axis=-1, keepdims=True) * step
        np.testing.assert_array_equal(current.numpy(), target.astype(np.float32))
        for mode, want in (("blank", self.states), ("exchange", self.states.flip(1))):
            actual, same = self.memory(*self.args, mode)
            torch.testing.assert_close(actual, want, rtol=0, atol=0)
            torch.testing.assert_close(same, score, rtol=0, atol=0)
        self.assertFalse(list(self.memory.parameters()))

    def test_isolated_correction(self):
        mem = self.memory
        original, score = mem(*self.args, "write")
        fixed = mem.axis.clone()
        changed = self.support[-1].copy()
        changed[self.support[2][:, 0] == 4] *= -1
        mem.replace(changed)
        changed.fill(0)
        after, reversed_score = mem(*self.args, "write")
        target = torch.where(self.groups == 4, -score, score)
        torch.testing.assert_close(reversed_score, target, rtol=0, atol=1e-14)
        self.assertTrue((after[self.groups == 4] != original[self.groups == 4]).any())
        torch.testing.assert_close(
            after[self.groups != 4], original[self.groups != 4], rtol=0, atol=0
        )
        torch.testing.assert_close(mem.axis, fixed, rtol=0, atol=0)
        mem.replace(mem.clean_signs)
        restored, s = mem(*self.args, "write")
        torch.testing.assert_close(restored, original, rtol=0, atol=0)
        torch.testing.assert_close(s, score, rtol=0, atol=0)

    def test_group_exclusion_and_clipping(self):
        keys, states, index, signs = self.support
        states = states.copy()
        states[:8] = states[:8, ::-1].copy()
        other = CaseMemory(keys, states, index, signs)
        torch.testing.assert_close(other.axis[0], self.memory.axis[0], rtol=0, atol=0)
        self.assertFalse(torch.equal(other.axis[1:], self.memory.axis[1:]))
        keys = np.zeros_like(keys)
        keys[:, 0] = 1
        keys[:, 1] = 0.01 * signs
        small = CaseMemory(keys, states, index, signs)
        query = torch.zeros_like(self.keys)
        query[:8, 1] = 1
        query[8:, 1] = -1
        result, score = small(query, self.states, self.groups, self.languages, "write")
        torch.testing.assert_close(score, query[:, 1].double(), rtol=0, atol=0)
        relative = (result - self.states).norm(dim=-1) / self.states.norm(dim=-1)
        torch.testing.assert_close(
            relative, torch.full_like(relative, 0.02), rtol=0, atol=1e-7
        )

    def test_invalid_support_and_atomic_updates(self):
        keys, states, index, signs = self.support
        for args in (
            (keys[:63], states, index, signs),
            (keys, np.ones_like(states), index, signs),
            (np.ones_like(keys), states, index, signs),
            (keys, states, np.zeros_like(index), signs),
            (keys, states, index, np.full(64, 0.9)),
        ):
            with self.assertRaises(ValueError):
                CaseMemory(*args)
        old = {k: v.clone() for k, v in self.memory.named_buffers()}
        bad = signs.copy()
        bad[:4] = 1
        with self.assertRaises(ValueError):
            self.memory.replace(bad)
        for name, v in self.memory.named_buffers():
            torch.testing.assert_close(v, old[name], rtol=0, atol=0)
        for i, value in enumerate(
            (
                torch.zeros_like(self.keys),
                self.states * torch.nan,
                self.groups + 1,
                self.languages - 1,
                "bad",
            )
        ):
            args = [*self.args, "write"]
            args[i] = value
            with self.assertRaises(ValueError):
                self.memory(*args)
