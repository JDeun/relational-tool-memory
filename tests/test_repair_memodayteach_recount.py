"""Synthetic checks for the R8627 reconstruction, without experiment artifacts."""

import unittest

import numpy as np
from rtm_repair_memodayteach_recount import check


class Recount(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(132)
        self.pairs = np.arange(64).reshape(32, 2) % 8
        self.score = rng.normal(size=(3, 3, 256, 7))
        days = np.eye(8, dtype=np.float32)
        self.shift = (np.arange(3)[:, None] + np.arange(256)) % 7 + 1
        self.raw = {
            key: rng.normal(size=(3, 2, 256, 8)).astype(np.float32)
            for key in ("logits", "hardLogits", "pairedLogits")
        }
        self.raw.update(
            oldLogits=rng.normal(size=(3, 256, 8)).astype(np.float32),
            linear=rng.normal(size=(3, 256)).astype(np.float32),
            values=days[(np.arange(8) + self.shift[..., None]) % 8],
            off=days[np.arange(256) % 8],
            timedOrder=np.random.default_rng(858404)
            .permutation(np.tile(np.arange(32), 8))
            .reshape(32, 8),
            timedPred=np.zeros((32, 4, 8), dtype=int),
            timedMask=np.zeros((32, 4, 8), dtype=bool),
        )
        self.raw["timedMask"][:, 3] = True

    def test_paths(self):
        raw = self.raw
        # With FP32 subtractions these margins tie, in FP64 they favor supplier.
        raw["logits"][0, :, 0, :2] = [[2**24, 0.25], [2**24, 0]]
        raw["margin"] = -np.ones((3, 256), dtype=np.float32)
        self.score[0, 0, 0, 0] = -1e-18
        pred = check(raw, self.pairs, self.score)["prediction"]
        self.assertEqual(pred.shape, (3, 22, 256, 32))
        self.assertEqual(pred.dtype, np.int64)
        self.assertEqual(pred[0, 14, 0, 0], 0)
        self.assertEqual(pred[0, 3, 0, 0], 1)
        for j in range(3):

            def pick(margin):
                return np.where(margin[:, None] >= 0, *self.pairs.T)

            def source(x):
                return x[:, 0] - x[:, 1]

            def select(key, j=j):
                a, b = raw[key][j]
                return pick(source(a) - source(b))

            def write(d, j=j):
                return (d + self.shift[j, :, None]) % 8

            joints, h, f = self.score.transpose(0, 1, 3, 2)
            mixed, hard, teacher = map(pick, joints[0, [j, 3, 4 + j]])
            copy = select("logits")
            primary = write(copy)
            off = np.broadcast_to((np.arange(256) % 8)[:, None], primary.shape)
            kept = copy == self.pairs[:, 0]
            expected = [
                primary,
                write(pick(source(raw["oldLogits"][j]))),
                write(select("hardLogits")),
                mixed,
                hard,
                teacher,
                pick(joints[1, j]),
                pick(joints[2, j]),
                pick(h[0, j]),
                pick(f[0, j]),
                pick(h[0, 3]),
                off,
                np.where(kept, off, primary),
                np.where(kept, primary, off),
                copy,
                write(mixed),
                write(select("pairedLogits")),
                pick(raw["linear"][j]),
                pick(joints[1, 3]),
                pick(f[0, 3]),
                pick(joints[2, 3]),
                write(pick(source(raw["logits"][j, 0]))),
            ]
            np.testing.assert_array_equal(pred[j], np.stack(expected))

    def test_timed_parity(self):
        raw = self.raw
        pred = check(raw, self.pairs, self.score)["prediction"]
        for a, c in enumerate((0, 3, 4, 16)):
            raw["timedPred"][:, a] = pred[
                0, c, np.arange(256).reshape(32, 8), raw["timedOrder"]
            ]
        np.testing.assert_array_equal(check(raw, self.pairs, self.score)["mismatch"], 0)
        raw["timedPred"][31, 1, :2] ^= 1
        raw["timedMask"][1, 3, 0] = False
        np.testing.assert_array_equal(
            check(raw, self.pairs, self.score)["mismatch"], [[0, 2, 0, 0], [0, 0, 0, 1]]
        )
        raw["timedOrder"][0, 0] ^= 1
        with self.assertRaises(ValueError):
            check(raw, self.pairs, self.score)
