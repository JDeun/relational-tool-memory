"""Ensure signed reply replay is restricted to the right channel and time."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import rtm_trust_joint_transfer as tx


class Transfer(unittest.TestCase):
    def test_families(self):
        fresh = tx.trial.fresh
        self.assertEqual(
            tuple(fresh.FAMILIES.values()), tuple(fresh.old.FAMILIES.values())
        )
        self.assertEqual(fresh.VERSIONS, tuple(range(1324, 1332)))
        for v in fresh.VERSIONS:
            with fresh.active(v):
                for run in (795, 796):
                    tx.provider.select_fixture(run)
                    a, c = tx.provider.SPLITS
                    for j in range(8):
                        x, y = (tx.provider.faulty_channel(s, j) for s in (a, c))
                        self.assertEqual(int(x) + int(y), int(run == 795))
                        if run == 795:
                            start, stop, _ = tx.provider.excursion(
                                tx.provider.domain(a), j
                            )
                            if v < 1328:
                                self.assertTrue(
                                    4 <= start <= 36 and 8 <= stop - start <= 20
                                )
                            else:
                                self.assertTrue(
                                    (2 <= start <= 7 or 38 <= start <= 43)
                                    and 5 <= stop - start <= 15
                                )

    def test_replay(self):
        src = SimpleNamespace(visible={1}, scope={"rows": [{}, {"degraded": [1, 2]}]})
        cached = {"1": [3, 4]}
        lookup = tx.Replies(src, "confirm", None, None, cached, None)
        with patch.object(tx.checks, "read", return_value=0) as get:
            with self.assertRaises(AssertionError):
                lookup[0]
            get.assert_not_called()
            self.assertEqual(lookup[1], 0)
            self.assertEqual(lookup[1], 0)
            get.assert_called_once_with(src, 1, "confirm")
            self.assertIsNone(src.call)
            self.assertEqual(lookup.packets, cached)
            self.assertEqual(src.scope["rows"][1]["degraded"], [1, 2])
