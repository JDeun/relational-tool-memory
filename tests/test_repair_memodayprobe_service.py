"""Synthetic receipt visibility, SQL call accounting and independent routing."""

import sqlite3
import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayprobe_service as service


def fixture():
    chosen = np.zeros((2, 3, 6, 512), dtype=bool)
    for reader in range(6):
        chosen[:, :, reader, reader % 4 :: 4] = True
    return chosen, np.random.default_rng(74).permutation(512)


class ProbeTest(unittest.TestCase):
    def test_independent_rules_and_budget(self):
        mask, perm = fixture()
        statements = []
        db = sqlite3.connect(":memory:")
        db.set_trace_callback(statements.append)
        with patch.object(service.sqlite3, "connect", return_value=db):
            out = service.observe(mask, perm)
        self.assertEqual(set(out), {"calls", "candidates", "observed"})
        self.assertEqual(out["calls"].shape, ())
        self.assertEqual(out["calls"], 4608)
        selects = [s for s in statements if s.strip().startswith("SELECT")]
        self.assertEqual(len(selects), 4608)
        for query, row in zip(selects, np.argwhere(mask)[:, -1], strict=True):
            policy, dest = divmod(int(perm[row]), 2)
            self.assertIn(f"WHERE policy = {policy} AND destination = {dest}", query)
        ordered = out["candidates"][perm.argsort()]
        rng = np.random.default_rng(864802)
        expected = np.vstack([rng.choice(8, 2, replace=False) for _ in range(256)])
        np.testing.assert_array_equal(ordered, expected.repeat(2, axis=0))
        self.assertTrue((ordered[:, 0] != ordered[:, 1]).all())
        self.assertTrue(((ordered >= 0) & (ordered < 8)).all())
        # Enumerate the four possible (A, B) pairs in canonical order.
        source = np.tile([0, 0, 0, 1, 1, 0, 1, 1], 64)[perm]
        days = out["candidates"][np.arange(512), source]
        np.testing.assert_array_equal(out["observed"], np.where(mask, days, -1))
        self.assertEqual(out["observed"].dtype, np.int64)

    def test_only_selected_reader_changes(self):
        mask, perm = fixture()
        old = service.observe(mask, perm)
        mask[0, 1, 3, [0, 3]] = [True, False]
        new = service.observe(mask, perm)
        np.testing.assert_array_equal(old["candidates"], new["candidates"])
        np.testing.assert_array_equal(
            np.argwhere(old["observed"] != new["observed"]),
            [[0, 1, 3, 0], [0, 1, 3, 3]],
        )

    def test_no_probes_before_validation(self):
        mask, perm = fixture()
        misplaced = mask.copy()
        misplaced[0, 0, 0, [0, 9]] = [False, True]
        with patch.object(service.sqlite3, "connect") as connect:
            for bad in [mask.astype(int), mask[..., :-1], misplaced, ~mask]:
                with self.assertRaises(ValueError):
                    service.observe(bad, perm)
            for bad in [
                perm.astype(float),
                perm[:-1],
                perm - 1,
                perm % 511,
                perm[:, None],
            ]:
                with self.assertRaises(ValueError):
                    service.observe(mask, bad)
            connect.assert_not_called()

    def test_missing_response_fails_closed(self):
        mask, perm = fixture()
        setup = service._provision

        def missing(db, offers):
            setup(db, offers)
            db.execute("PRAGMA query_only = OFF")
            db.execute("DELETE FROM routing")
            db.execute("PRAGMA query_only = ON")

        with (
            patch.object(service, "_provision", side_effect=missing),
            self.assertRaises(RuntimeError),
        ):
            service.observe(mask, perm)
