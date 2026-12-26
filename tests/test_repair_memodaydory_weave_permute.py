"""Synthetic checks for the support permutation diagnostic."""

import unittest

import numpy as np
import torch
from rtm_repair_memodaydory_weave_permute_score import masks, score, study, summarize


class TestPermutation(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.y = np.random.default_rng(88).integers(0, 2, (8, 6, 2)).astype(bool)
        self.ctx = torch.arange(6).repeat(8, 1)
        self.z = torch.randn(
            8,
            6,
            2,
            2,
            12,
            dtype=torch.float64,
            generator=torch.Generator().manual_seed(4672),
        )
        self.e = study.trial.build(self.z, torch.from_numpy(self.y), self.ctx)

    def test_support(self):
        subsets, changed = masks(self.y)
        a = self.e["signs"].numpy()
        reshaped = (
            study.rearrange(self.e, whole=False)["signs"]
            .reshape(192, 120, 5, 2)
            .numpy()
        )
        self.assertTrue((reshaped[:, :, :, 0] == a[:, None, :, 0]).all())
        self.assertTrue(
            np.array_equal(changed, (reshaped[:, :, :, 1] != a[:, None, :, 1]).any(-1))
        )
        for r in range(192):
            for j, p in enumerate(study.ORDER):
                expected = all(a[r, i, 0] == a[r, k, 0] for i, k in enumerate(p))
                self.assertEqual(expected, subsets["within"][r, j])
                if expected:
                    self.assertCountEqual(
                        list(map(tuple, a[r])), list(map(tuple, reshaped[r, j]))
                    )
        self.assertTrue(np.array_equal(reshaped[:, 0], a))

    def test_isolation(self):
        y = self.y.copy()
        y[3, 4, :] ^= True
        alt = study.trial.build(self.z, torch.from_numpy(y), self.ctx)
        sl = slice(88, 92)
        for k in self.e:
            self.assertTrue(torch.equal(self.e[k][sl], alt[k][sl]))

    def test_constant(self):
        bits = np.zeros((2, 8, 4, 24, 120), bool)
        y = np.ones_like(self.y)
        ans = score(bits, y)
        self.assertFalse(ans["criterion"])
        for row in ans["panels"]:
            for m in row["arms"].values():
                self.assertEqual(
                    (m["mutableRows"], m["flippedRows"], m["delta120"]), (0, 0, 0)
                )
        bits[0, 0, 0, 0, 1] = 1
        with self.assertRaises(ArithmeticError):
            score(bits, y)

    def test_exact_rate(self):
        subsets, changed = masks(self.y)
        for mask in subsets.values():
            observed = changed & mask
            m = summarize(observed, np.zeros(192, bool), mask, changed)
            x = sum(
                120 * int(a.sum()) // int(b.sum())
                for a, b in zip(observed, mask, strict=True)
            )
            self.assertGreater(x, 0)
            self.assertEqual(m["delta120"], x)
            self.assertEqual(sum(m["omit120"]), 7 * x)
            self.assertEqual(m["flippedRows"], m["mutableRows"])
            self.assertEqual(m["hurtRows"], 0)
            self.assertEqual(m["meanHits"], 192 - x / 120)

    def test_axes(self):
        prev = (
            np.random.default_rng(99)
            .integers(0, 2, (2, 8, len(study.trial.ARMS), 24))
            .astype(bool)
        )
        for i, k in enumerate(study.ARMS):
            np.testing.assert_array_equal(
                study.identity(prev)[:, :, i], prev[:, :, study.trial.ARMS.index(k)]
            )
        with self.assertRaises(ValueError):
            study.record(prev, "bad")

    @torch.no_grad()
    def test_order_control(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(88)
            m, f = study.Weave(), study.Weave()
        data = {k: v[:5] for k, v in self.e.items()}
        alt = study.panel(data, m, f, whole=False)
        null = study.panel(data, m, f, whole=True)
        self.assertTrue(np.array_equal(alt[:, :, 0], null[:, :, 0]))
        self.assertTrue((null == null[:, :, :1]).all())
        self.assertTrue(np.array_equal(alt[0], alt[-1]))
