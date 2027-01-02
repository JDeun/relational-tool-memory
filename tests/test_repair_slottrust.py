import unittest

import numpy as np
import rtm_repair_slotread_data as d
import rtm_repair_slottrust_policy as src
import rtm_repair_slottrust_score as grade


class SlotTrust(unittest.TestCase):
    def test_direction_and_midpoint(self):
        c = src.relation()
        np.testing.assert_allclose(c, -c[::-1], rtol=0, atol=1e-14)
        self.assertTrue((np.diff(c) > 0).all())
        self.assertAlmostEqual(c[10], 0.0)

    def test_conflict_threshold_and_common(self):
        # Strong first, (+,-). At c=0, the required probability of
        # requesting weak is a/(a+b). At c=-1 it drops to one half.
        p = np.full((4, 2, 48, 2), 0.4)
        p[1] = 0.25
        p[2] = 0.25 / 0.85
        action = src.action(p, np.full(21, -1.0))
        np.testing.assert_array_equal(action[:, 1, 0, 0, 2, 0, 0, 0], [1, -1, 1, 1])
        self.assertTrue((action[:, 0, 0, 0, 2, 0] == -1).all())
        self.assertTrue((action[:, :, :, 0, 2, 1] == 1).all())
        self.assertTrue((action[:, :, :, 1, 2, 1] == -1).all())

    def test_ties_and_weighting(self):
        vote = np.ones((3, 2, 48, 2))
        lex = np.tile([1, -1, 0], 16)
        total, good, p = src.reliability(vote, lex, np.zeros(48, dtype=int))
        np.testing.assert_array_equal(total, np.full((3, 3), 16))
        np.testing.assert_array_equal(good, total)
        np.testing.assert_allclose(p, 17 / 18)
        post = src.posterior(vote, lex, p, 0.8)
        np.testing.assert_allclose(post[3, 0, :3, 0], [0.8, 0.2, 0.5])

    def test_basis_free_control(self):
        shape = (2, 4, 2, 2, 2, 4, 2, 21, 48)
        u = d.SIGNS.T[:, :, None, None, None]
        r = grade.expected(
            np.zeros((17, 21)), np.broadcast_to(u, shape), np.arange(48) % 2
        )
        np.testing.assert_allclose(r, 0.65, rtol=0, atol=1e-13)
        both = np.ones(shape, dtype=np.int8)
        r = grade.expected(np.zeros((17, 21)), both, np.arange(48) % 2)
        np.testing.assert_allclose(r, 0.5, rtol=0, atol=1e-13)
