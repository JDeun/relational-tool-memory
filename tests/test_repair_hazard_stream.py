import unittest

import numpy as np
import rtm_repair_hazard_stream as src


class Schedule(unittest.TestCase):
    def test_display_is_separate_from_reward_source(self):
        a, b, half = src.schedule()
        self.assertTrue(((a >= 151) & (a <= 279) & (b >= 441) & (b <= 569)).all())
        self.assertTrue((half.sum(-1) == 12).all())
        self.assertGreater(len(set(a.flat)), 1)
        ticket = np.broadcast_to(np.tile(np.arange(48), 15), (*a.shape, 720))
        pairs = np.arange(48).reshape(24, 2)
        show, target = src.scenarios(ticket, pairs, a, b, half)
        t = np.arange(720)
        changed = (t >= a[..., None]) & (t < b[..., None])
        picked = np.take_along_axis(half, ticket // 2, -1)
        eq = np.testing.assert_array_equal
        eq(ticket, show[0])
        eq(show[1], ticket ^ 1)
        eq(show[2], ticket ^ changed)
        eq(show[3], ticket ^ (changed & picked))
        eq(show[4], show[0])
        eq(target[:4], show[:4])
        eq(target[4], show[2])

    def test_invalid_change(self):
        a, b, half = src.schedule()
        ticket = np.zeros((*a.shape, 720), int)
        pairs = np.arange(48).reshape(24, 2)
        for bad in ((a, a, half), (b, a, half), (a, b, ~np.ones_like(half))):
            with self.assertRaises(ValueError):
                src.scenarios(ticket, pairs, *bad)
