import unittest

import numpy as np
import rtm_repair_memonumeric_data as p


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

    def test_numbers(self):
        np.testing.assert_array_equal(
            p.summaries("([2,-4],6)"), [2, 6, 4, 4 / 3, -4, -4, 6, 10, -8, 6]
        )
        np.testing.assert_array_equal(p.summaries("('09:17',)")[:4], [9, 17, 26, 13])
        self.assertIsNone(p.summaries("('unit7',False)"))
        np.testing.assert_array_equal(p.numeric("('word',)", "4"), 0.0)
        self.assertAlmostEqual(np.linalg.norm(p.numeric("(1,3)", "4")), 1.0)

    def test_pair(self):
        calls = np.array([["(1,4)", "5", "3"], ["(4,8)", "5", "12"]])
        z = np.ones((2, 2, 3))
        f = p.extend(calls, z)
        np.testing.assert_array_equal(f[..., :3], z)
        np.testing.assert_array_equal(f[0, 0, 3:], p.numeric("(1,4)", "5"))
        calls[0, 2] = "42"
        np.testing.assert_array_equal(p.extend(calls, z)[:, 0], f[:, 0])
        with self.assertRaises(ValueError):
            p.extend(calls, z[:1])

    def test_overflow(self):
        with self.assertRaises(ValueError):
            p.summaries("(1e400,)")
