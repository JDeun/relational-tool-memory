"""Synthetic twin ledgers, correlated noise and exact recheck accounting."""

import sqlite3
import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaytwin_service as service


class TwinServiceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.perm = np.random.default_rng(61).permutation(256)
        cls.public, cls.private = service.generate(71, cls.perm)

    def setUp(self):
        self.mask = np.zeros((2, 2, 256, 32), dtype=bool)
        self.mask[..., 0::8] = True
        self.mask[0, :, :, 1::8] = True
        self.mask[1, 0, :, 2::8] = True
        self.mask[1, 1, :, 7::8] = True

    def test_clean_ledgers_and_noisy_worlds(self):
        x, hidden = self.public, self.private
        self.assertEqual(set(x), {"flags", "offers", "received", "calls"})
        self.assertEqual(set(hidden), {"truth", "error", "recheckError"})
        for value in x.values():
            self.assertEqual(value.dtype, np.int64)
        self.assertEqual(hidden["truth"].dtype, np.int64)
        self.assertEqual(hidden["error"].dtype, bool)
        self.assertEqual(hidden["recheckError"].dtype, bool)
        np.testing.assert_array_equal(x["calls"], [8192, 8192])
        self.assertEqual(x["flags"].shape, (2, 256, 32, 2))
        self.assertEqual(x["offers"].shape, (2, 256, 32, 2))
        self.assertEqual(x["received"].shape, (2, 2, 256, 32))
        for field in ("flags", "offers"):
            self.assertFalse(np.array_equal(x[field][0], x[field][1]))
        for i, r in enumerate(self.perm % 4):
            keep = x["flags"][:, i, :, r // 2] == r % 2
            pair = x["offers"][:, i]
            expected = np.where(keep, pair[..., 0], pair[..., 1])
            np.testing.assert_array_equal(hidden["truth"][:, i], expected)

        noise = np.random.default_rng(np.random.SeedSequence(71).spawn(3)[2])
        a, b = (noise.random((256, 32)) < 0.2 for _ in range(2))
        error = np.stack([np.stack([a, b]), np.stack([a, a])])
        np.testing.assert_array_equal(hidden["error"], error)
        np.testing.assert_array_equal(
            hidden["recheckError"], noise.random((256, 32)) < 0.08
        )
        np.testing.assert_array_equal(x["received"] != hidden["truth"], error)
        self.assertTrue((x["received"][..., None] == x["offers"]).any(-1).all())

    def test_shared_noisy_a_and_actual_query_scope(self):
        queries = []
        db = sqlite3.connect(":memory:")
        db.set_trace_callback(
            lambda s: queries.append(s) if s.strip().startswith("SELECT") else None
        )
        with patch.object(service.sqlite3, "connect", return_value=db):
            observed, calls = service.observe(self.mask, self.public, self.private)
        self.assertEqual(len(queries), 8192)
        for query, account in zip(
            queries, np.nonzero(self.mask.reshape(2, 2, -1))[2], strict=True
        ):
            self.assertIn(f"WHERE account = {account}\n", query)
        np.testing.assert_array_equal(calls, np.full((2, 2), 2048))
        self.assertEqual(calls.dtype, np.int64)
        self.assertEqual(observed.dtype, np.int64)
        truth = self.private["truth"][0]
        pair = self.public["offers"][0]
        opposite = np.where(truth == pair[..., 0], pair[..., 1], pair[..., 0])
        reply = np.where(self.private["recheckError"], opposite, truth)
        np.testing.assert_array_equal(observed, np.where(self.mask, reply, -1))

        # Changes to B and to public damaged receipts never affect a recheck.
        public = {"offers": self.public["offers"].copy()}
        public["offers"][1] = public["offers"][1, ..., ::-1]
        altered = {**self.private, "truth": self.private["truth"].copy()}
        altered["truth"][1] = public["offers"][1].sum(-1) - altered["truth"][1]
        again, _ = service.observe(self.mask, public, altered)
        np.testing.assert_array_equal(again, observed)

    def test_reject_bad_masks_and_noise_before_sql(self):
        shifted = self.mask.copy()
        shifted[0, 0, 0, [1, 10]] ^= True
        with patch.object(service.sqlite3, "connect") as connect:
            for mask in (self.mask[:0], self.mask[0], self.mask.astype(int), shifted):
                with self.assertRaises(ValueError):
                    service.observe(mask, self.public, self.private)
            with self.assertRaises(ValueError):
                service.observe(
                    self.mask,
                    self.public,
                    {**self.private, "recheckError": self.private["error"]},
                )
            connect.assert_not_called()
        with self.assertRaises(TypeError):
            service.generate(True, self.perm)
        with self.assertRaises(ValueError):
            service.generate(43, self.perm[:-1])
