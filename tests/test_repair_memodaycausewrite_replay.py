"""Synthetic evidence, independent cause enumeration and transcript checks."""

import unittest
from itertools import product
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaycausewrite_replay as verify
from rtm_repair_memodaytwincache_data import generate
from rtm_repair_memodaytwincache_measure import measure

eq = np.testing.assert_array_equal


def brute(groups):
    words = ("", "0", "1", "00", "10", "11")
    weights = []
    for q, e in ((1, 12), (12, 1)):
        total = 0
        for bits in product((0, 1), repeat=len(groups)):
            mass = 1
            for flip, group in zip(bits, groups, strict=True):
                mass *= q if flip else 32 - q
                for reply in words[group]:
                    mass *= e if int(reply) != flip else 32 - e
            total += mass
        weights.append(total)
    return 2 if weights[0] == weights[1] else int(weights[1] > weights[0])


class Inference(unittest.TestCase):
    def test_exact(self):
        rows = np.array(list(product(range(6), repeat=4)), np.int8)
        groups = np.pad(rows, ((0, 0), (0, 28)))
        actual = verify.infer(groups)
        self.assertEqual(actual.dtype, np.uint8)
        expected = np.array([brute(row) for row in rows])
        eq(actual, np.broadcast_to(expected[:, None], groups.shape))
        eq(verify.infer(groups[:, ::-1]), actual)

    def test_singletons_tie(self):
        groups = np.zeros(32, np.int64)
        groups[:8] = [1, 2] * 4
        eq(verify.infer(groups), 2)
        groups[:2] = [0, 4]
        eq(verify.infer(groups), 0)
        groups[:2] = [0, 5]
        eq(verify.infer(groups), 1)

    def test_malformed(self):
        for groups in (
            np.zeros(31, int),
            np.zeros(32, float),
            np.full(32, 6),
            np.full(32, -1),
            np.ones(32, int),
        ):
            with self.assertRaises(ValueError):
                verify.infer(groups)


class Replayed(unittest.TestCase):
    def test_synthetic_sql(self):
        route = np.arange(64, dtype=np.int32).reshape(32, 2)
        generated = generate(route, 72)
        bank = generated | measure(generated)
        with (
            patch.object(verify.history, "read", return_value={"route": route}),
            patch.object(verify, "generate", return_value=generated) as gen,
        ):
            ticks, cause, prior = verify.replay(bank)
            gen.assert_called_once_with(route, 961801)
            for key in ("ns", "schedule", "reply", "prob"):
                damaged = bank[key].copy()
                damaged.flat[0] = 0 if key == "ns" else 9
                with (
                    self.subTest(key=key),
                    self.assertRaises((AssertionError, ValueError)),
                ):
                    verify.replay(bank | {key: damaged})
        for a in (ticks, cause, prior):
            self.assertEqual(a.shape, (512, 2, 2, 4, 32))
            self.assertEqual(a.dtype, np.uint8)
            eq(a[..., :2, :], a[..., 2:, :])
        eq(prior, np.broadcast_to(bank["old"][:, None, None, None, :] + 1, prior.shape))
        probability = bank["prob"][..., 4, :]
        eq(ticks, 1 + (prior.astype(int) - 1) * np.sign(0.5 - probability))
        eq(cause, np.broadcast_to(cause[..., :1], cause.shape))
