import unittest

import numpy as np
import rtm_repair_shiftconflict_policy as p
from test_repair_writevalue_score import fixture


class Trigger(unittest.TestCase):
    def test_disagreement_and_confidence(self):
        index, _, _, state, _, _ = fixture()
        d = np.full((4, 128), 0.5)
        part = np.broadcast_to([[0.5, -0.3], [-0.5, 0.2]], (4, 128, 2, 2)).copy()
        c = np.full_like(state, 0.75, dtype=float)

        def triggered():
            return p.decide(index[:, :2], state, c, d, part)

        self.assertTrue(triggered().all())
        part *= -1
        d *= -1
        self.assertTrue(triggered().all())
        c[:3] = 0.72
        self.assertFalse(triggered()[:3].any())
        self.assertTrue(triggered()[3:].all())
        part[:, :, 0, :] = part[:, :, 1, :]
        self.assertFalse(triggered().any())
        with self.assertRaises(ValueError):
            p.decide(index[:, :2], state, c, 2 * d, part * 4)
