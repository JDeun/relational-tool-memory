import unittest

import numpy as np
import rtm_repair_memodaydory_honeyprion as h


class Restore(unittest.TestCase):
    def test_source_retained(self):
        b, _ = h.s.batch(np.random.default_rng(964342), 20)
        prior = b.ledger.reading.copy()
        rows = np.arange(20) * 4
        for case in ("error", "late"):
            item, idx = h.delayed(b, rows, 2, case)
            self.assertFalse(np.shares_memory(item.ledger.mask, b.ledger.mask))
            if case == "late":
                self.assertTrue(b.ledger.mask[idx, 2].all())
                self.assertFalse(item.ledger.mask[idx, 2].any())
            else:
                self.assertTrue(np.all(item.ledger.reading[idx, 2] != prior[idx, 2]))
            np.testing.assert_array_equal(prior, b.ledger.reading)
