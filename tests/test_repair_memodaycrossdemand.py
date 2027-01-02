"""Checks for ordering, confidence, and split-versus-matched output counts."""

import unittest

import numpy as np
import rtm_repair_memodaycrossdemand_data as d
from rtm_repair_memodaycrossdemand_score import grade, site_counts


class TrustTransfer(unittest.TestCase):
    def test_halfway_and_order(self):
        levels = np.array([0.75, 0.625, 0.875])
        p = np.array([0.5, 0.6875, 0.8125, 0.1875, 0.01, 1])
        np.testing.assert_array_equal(d.discretize(p, levels), [1, 1, 0, 0, 2, 2])
        for bad in (np.ones(3), np.array([0.6, 0.7, np.nan])):
            with self.assertRaises(ValueError):
                d.discretize(p, bad)

    def test_both_sources(self):
        levels = np.array([0.75, 0.625, 0.875])
        y = d.anchor.layout()[0]
        p = np.array([0.0, 0.5, 1.0, 0.75])
        plain = np.stack([2 * y - 1] * 2)
        panel = np.broadcast_to(y.transpose(2, 0, 1), (2, 3, 3, 2, 64, 4))
        off = np.zeros((2, 64, 4), int)
        counts = site_counts(p, levels, panel, plain, off, y)
        # Agreement is immune to a wrong source for a perfect reader.
        self.assertTrue((counts[:, :, :, :, :4, 0] == 8).all())
        self.assertTrue((counts[0, 0, :, :, :4, 1] == 8).all())
        self.assertTrue((counts[1, 0, :, :, :4, 1] == 8).all())
        self.assertFalse(counts[2, 0, :, :, :4, 1].any())
        self.assertTrue((counts[2, 1, :, :, :4, 1] == 8).all())
        self.assertTrue((counts[1, :, :, :, 5, 1] == 4).all())
        self.assertTrue((counts[:, :, :, :, 4, :] == 4).all())

    def test_agree_loss_blocks_pass(self):
        h = np.full((64, 4, 5, 2, 6, 2), 100.0)
        h[:, :3, 2, :, 0, 1] += 20
        h[:, 3, 2, :, 0, 1] -= 50
        s = grade(h)
        self.assertTrue(s["passed"].all())
        np.testing.assert_allclose(s["point"], 20)
        h[:, :3, 2, :, 0, 0] -= 2
        self.assertFalse(grade(h)["passed"][:, 2].any())
