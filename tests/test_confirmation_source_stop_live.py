import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_stop_live as live
import torch


class MockReader:
    @staticmethod
    def features(z, kind):
        return torch.cat((z[..., 0] * z[..., 1], z[..., 0] * z[..., 1]), 1)


class TestStopLive(unittest.TestCase):
    def test_layout(self):
        s = live.rows()
        self.assertEqual(s.shape, (2448, 4))
        self.assertEqual(len(np.unique(s, axis=0)), 2448)
        z, _w, _u = live.encode(s)
        self.assertEqual(z.shape, (2448, 8, 2))
        x, _ = live.features(MockReader(), z)
        donor, bad, fixed = live.correction(MockReader(), s, z, x)
        self.assertTrue(torch.equal(x[0], fixed))
        np.testing.assert_array_equal(donor[donor], np.arange(len(s)))
        self.assertTrue((x[-1, :, 0:16:2] == 0).all())
        self.assertTrue((x[-1] == x[-1, donor]).all())
        self.assertTrue((x[-2, :, 16:] == 0).all())
        self.assertFalse(torch.equal(x[0], bad))

    def test_bad(self):
        for row in ((1, 8, 1, 0), (2, 3, 1, 1), (64, 1, 9, 3), (16, 1, 2, 6)):
            with self.assertRaises(ValueError):
                live.encode(np.array([row]))
