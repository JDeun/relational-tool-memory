import unittest

import numpy as np
import rtm_repair_memoaux_data as p


class TestPanel(unittest.TestCase):
    def test_layout(self):
        d = p.layouts()
        self.assertEqual(d["rows"].shape, (1024, 5))
        self.assertEqual(d["trainRows"].shape, (256, 5))
        np.testing.assert_array_equal(np.bincount(d["trainRows"][:, 0]), 4)
        np.testing.assert_array_equal(np.bincount(d["liveWorld"]), 16)
        for k in range(1, 5):
            np.testing.assert_array_equal(np.bincount(d["rows"][d["liveRows"], k]), 32)

    def test_parity(self):
        rows = p.ROWS
        labels = rows[:, 2:4, None] ^ p.WORLDS.T
        for k in (0, 1):
            self.assertTrue((labels[:, k].sum(-1) == 2).all())
        self.assertTrue(
            ((labels[:, 0] ^ labels[:, 1] ^ rows[:, 4, None]).sum(-1) == 2).all()
        )

    def test_reuse(self):
        items = p.prior.factories()
        old = {"runs": np.zeros((32, 2, 2, 3)), "names": []}
        with self.assertRaises(ValueError):
            p.panel(items + items, [], old)
