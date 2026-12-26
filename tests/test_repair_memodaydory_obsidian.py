"""OBSIDIAN hand checks. No model, study seed or result required."""

import math
import unittest

import rtm_repair_memodaydory_obsidian as o
import torch


class TestObsidian(unittest.TestCase):
    def setUp(self):
        self.state = torch.arange(6, dtype=torch.float64).reshape(1, 1, 3, 2)
        self.query = torch.tensor([[[0.0, 0.5, 0.0]]], dtype=torch.float64)
        self.effect = torch.tensor([[[2.0, -3.0]]], dtype=torch.float64)

    def test_clean_projection(self):
        raw, _ = o.read(self.state, self.query, None, "clean")
        torch.testing.assert_close(raw, self.state[:, :, 1] / (2 * math.sqrt(3)))

    def test_nonunit_query(self):
        base = self.state.clone()
        raw, saved = o.read(self.state, self.query, self.effect, "temporary")
        expected = base[:, :, 1] / (2 * math.sqrt(3)) + self.effect
        torch.testing.assert_close(raw, expected)
        torch.testing.assert_close(saved, base)
        self.assertIs(saved, self.state)

    def test_keep_only_selected_axis(self):
        expected = self.state.clone()
        expected[:, :, 1] += 2 * math.sqrt(3) * self.effect
        raw, saved = o.read(self.state, self.query, self.effect, "persist")
        torch.testing.assert_close(saved, expected)
        direct, plain = o.read(self.state, self.query, self.effect, "direct")
        torch.testing.assert_close(raw, direct)
        self.assertIs(plain, self.state)

    def test_zero_direction(self):
        with self.assertRaises(ArithmeticError):
            o.read(self.state, 0 * self.query, self.effect, "temporary")

    def test_bad_mode(self):
        with self.assertRaises(ValueError):
            o.read(self.state, self.query, self.effect, "drop")

    def test_heads_do_not_mix(self):
        state = self.state.repeat(1, 2, 1, 1)
        query = torch.cat((self.query, -self.query), 1)
        effect = torch.cat((self.effect, self.effect * 0), 1)
        raw, saved = o.read(state, query, effect, "persist")
        base, _ = o.read(state, query, None, "clean")
        torch.testing.assert_close(raw - base, effect)
        torch.testing.assert_close(saved[:, 1], state[:, 1])
