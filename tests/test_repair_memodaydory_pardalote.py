"""PARDALOTE hand tests without study inputs."""

import unittest

import rtm_repair_memodaydory_pardalote as p
import torch


class Hand(unittest.TestCase):
    def test_partial_cache(self):
        rows = p.plan((1, 3, 1), "keep", False)
        self.assertEqual(rows[0]["fold"], 544)
        self.assertEqual(rows[2]["misses"], 64)
        self.assertEqual(rows[2]["held"], 128)
        self.assertEqual(rows[3]["misses"], 64)
        self.assertEqual(rows[3]["reference"], 1024)
        self.assertEqual(p.plan((1, 3, 1), "previous", False)[2]["misses"], 96)
        self.assertEqual(p.plan((1, 3, 1), "keep", True)[2]["outputSlots"], 16)

    def test_containment(self):
        self.assertLess(set(p.request(1)), set(p.request(0)))
        self.assertLess(set(p.request(0)), set(p.request(2)))
        self.assertTrue(set(p.request(1)).isdisjoint(p.request(3)))
        self.assertEqual(len(p.request(2)), 136)

    def test_projection(self):
        cfg, w, ids = p.s.fixture(76, rows=3, length=2)
        net = p.s.Dory(cfg, w, p.s.recurrent)
        x = w["model.embed_tokens.weight"][ids]
        a = x.new_full((2, 8), 0.375)
        b = x.new_full((2, 8), -0.125)
        parts = p.raw_rows(net, x, a, b)
        cache = {}
        for i in (2, 0, 4, 1, 3):
            z, miss = p.project(net, parts, cache, i, "keep")
            self.assertEqual(miss, 136 if i == 2 else 0)
            t = p.SIGNAL[i]
            y = p.s.prefix(net, x, (a * t, b * t), p.ACTION[i], p.s.recurrent)
            torch.testing.assert_close(p.read(net, x, i, z), y, rtol=0, atol=1e-12)
