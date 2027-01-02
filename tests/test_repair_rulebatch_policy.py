import unittest

import numpy as np
import rtm_repair_rulebatch_policy as p


class Faults(unittest.TestCase):
    def test_reference(self):
        x = p.controls()
        np.testing.assert_array_equal(x["flips"], [0, 1, 1, 2])
        for j in [0, 1]:
            np.testing.assert_array_equal(x["reference"][3, j], x["known"][j, ::-1])

    def test_mask(self):
        c = np.full((16, 4, 2), 2)
        aligned = np.zeros_like(c)
        state = p.actions({"category": c, "aligned": aligned})
        self.assertEqual(state.shape, (4, 16, 4, 2, 136))
        expected = np.broadcast_to(np.arange(4)[:, None, None], (4, 2, 136))
        for slot in p.REMOVED:
            for table in state[1:]:
                np.testing.assert_array_equal(table[slot], expected)
        c[:] = 3
        np.testing.assert_array_equal(
            p.actions({"category": c, "aligned": aligned}),
            np.tile(expected, (4, 16, 1, 1, 1)),
        )

    def test_direction(self):
        self.assertTrue((p.evidence(0, 0)[:, 2] > 0).all())
        self.assertTrue((p.evidence(0, 2)[:, 2] < 0).all())
