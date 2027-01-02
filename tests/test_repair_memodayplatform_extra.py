import unittest

import numpy as np
from rtm_repair_memodayplatform_data import corrupt
from rtm_repair_memodayplatform_extra import route, shuffle


class RoutingTest(unittest.TestCase):
    def setUp(self):
        self.h = np.tile([2, 5, 2], (64, 2, 1))
        self.c = np.tile([1] * 3 + [0] * 5, 8)
        self.p = self.h[:, 0].copy()
        self.p[self.c == 0] = -1

    def test_controlled_noise_and_separation(self):
        panels = corrupt(self.p, self.c, np.random.default_rng(4))
        self.assertTrue(np.all(panels[:, self.c == 0] == -1))
        changed = panels[:, :, 2] == 5
        np.testing.assert_array_equal(changed.sum(1), [0, 6, 18])
        self.assertFalse((changed[1] & ~changed[2]).any())
        for m in range(3):
            bit, masks, weight = route(
                self.h, np.zeros(64, int), self.c, panels[m], shuffle(1)
            )
            np.testing.assert_array_equal(bit, changed[m])
            np.testing.assert_array_equal(masks.reshape(3, 8, 8).sum(2), 3)
            np.testing.assert_array_equal(weight, self.c + 2 - 4 * bit)
            np.testing.assert_array_equal(masks[2, changed[m]], 0)

    def test_version_erases_old_agreement(self):
        _, mask, w = route(self.h, np.ones(64, int), self.c, self.p, shuffle(1))
        np.testing.assert_array_equal(w, self.c)
        np.testing.assert_array_equal(mask[2], self.c)
