"""Validate within-site disagreement and R9644 replay on artificial transcripts."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaycausesafe_audit as verify
from rtm_repair_memodaytwincache_data import generate
from rtm_repair_memodaytwincache_measure import measure

eq = np.testing.assert_array_equal


class Diversity(unittest.TestCase):
    def test_pairwise(self):
        sites = np.tile([31, 5, 6, 9, 0, 4, 5, 31], (4, 1))
        replies = np.tile([1, -1, 1, -1, 1, -1, -1, 1], (4, 1))
        replies[1, 6] = 1
        replies[2, 7] = -1
        sites[3] = np.arange(8)
        expected = np.repeat([[False], [True], [True], [False]], 32, axis=1)
        eq(verify.differing(sites, replies), expected)
        eq(verify.differing(sites[:, ::-1], -replies[:, ::-1]), expected)

    def test_malformed(self):
        for sites, replies in (
            (np.zeros(8, int), np.ones(8)),
            (np.arange(8) + 25, np.ones(8)),
            (np.arange(8), np.zeros(8)),
            (np.arange(8), np.ones(7)),
        ):
            with self.assertRaises(ValueError):
                verify.differing(sites, replies)

    def test_sql_replay(self):
        route = np.arange(64, dtype=np.int32).reshape(32, 2)
        generated = generate(route, 517)
        bank = generated | measure(generated)
        with (
            patch.object(verify.history, "read", return_value={"route": route}),
            patch.object(verify, "generate", return_value=generated) as gen,
        ):
            ticks, cause, prior, diverse = verify.replay(bank)
            gen.assert_called_once_with(route, 964401)
            for key in ("ns", "schedule", "reply", "prob"):
                damaged = bank[key].copy()
                damaged.flat[0] = 0 if key == "ns" else 9
                with (
                    self.subTest(key=key),
                    self.assertRaises((AssertionError, ValueError)),
                ):
                    verify.replay(bank | {key: damaged})
        for a in (ticks, cause, prior, diverse):
            self.assertEqual(a.shape, (512, 2, 2, 4, 32))
            self.assertEqual(a.dtype, np.bool_ if a is diverse else np.uint8)
            eq(a[..., :2, :], a[..., 2:, :])
        eq(prior, np.broadcast_to(bank["old"][:, None, None, None, :] + 1, prior.shape))
        probability = bank["prob"][..., 4, :]
        eq(ticks, 1 + (prior.astype(int) - 1) * np.sign(0.5 - probability))
        eq(diverse[:, 1], False)
        eq(diverse[..., ::2, :], False)
        self.assertTrue(diverse[:, 0, :, 1].any())
        sites = bank["site"][..., 4, :]
        replies = bank["reply"][..., 4, :]
        for idx in np.ndindex(sites.shape[:-1]):
            pairs = set(zip(sites[idx].tolist(), replies[idx].tolist(), strict=True))
            expected = len(pairs) > len(set(sites[idx]))
            self.assertEqual(diverse[idx][0], expected)
        eq(diverse, np.broadcast_to(diverse[..., :1], diverse.shape))
