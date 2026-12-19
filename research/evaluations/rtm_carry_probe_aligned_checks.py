"""R1884–89. Check attribution, swaps, signed replay and the fixed test schedule."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_carry_probe_aligned_data as data
import rtm_carry_probe_temporal_cross_score as cross


class AlignedTests(unittest.TestCase):
    def test_links(self):
        lag = np.array([[-1, 0, 1, 2, 3], [0, 1, 2, 3, 4], [0, 1, 2, 0, 1]])
        order = cross.study.permutation(lag)
        r, t = np.where(lag > 0)
        np.testing.assert_array_equal(t[order], t)
        self.assertTrue((r[order] != r).all())
        parts = cross.distribute(np.zeros(3), np.ones(3), np.ones(3), np.ones(3))
        np.testing.assert_array_equal(np.stack(parts), 0.5)

    def test_receipts(self):
        rows = data.trial.b.fresh.read(data.acquire.PATH)["rows"]
        self.assertEqual(len(rows), 128)
        for r in rows:
            self.assertEqual(len(r["checks"]), 8)
            for c in r["checks"]:
                if c["branch"]:
                    self.assertEqual(len(c["packets"]), 2)
                else:
                    self.assertNotIn("packets", c)
        with patch.object(data.acquire.provider, "witnesses", side_effect=RuntimeError):
            source = data.acquire.histories()
            try:
                _, _, _, scope, args, ledger = next(source)
                saved = rows[0]["checks"]
                self.assertEqual(
                    data.acquire.receive(scope, args, ledger, self.fail, saved), saved
                )
                wrong = [v | {"bit": 1 - v["bit"]} for v in saved]
                with self.assertRaises(AssertionError):
                    data.acquire.receive(scope, args, ledger, self.fail, wrong)
            finally:
                source.close()
