import unittest

import numpy as np
import rtm_repair_memoselective_recap as r


class TestRecap(unittest.TestCase):
    def test_agreement_not_accuracy(self):
        m = np.zeros((2, 1, 3, 24))
        m[..., 0] = [1, 0, -1]
        m[..., 18] = [2, 0, -2]
        m[1, 0, 0, 18] = -2
        diff, ties, score = r.imitation({"vote": np.sign(m), "margins": m})
        np.testing.assert_array_equal(diff, [0, 1])
        np.testing.assert_array_equal(ties, [1, 1])
        np.testing.assert_allclose(score, [0, -4])

    def test_post(self):
        from rtm_repair_memodisplay_score import target

        v = np.broadcast_to(target()[None, ..., None], (2, 4, 1024, 24))
        switch = np.tile(np.repeat([64, 32, 25, 39], 2), 6)
        z = {
            "switch": switch,
            "truth": np.zeros((48, 1, 64, 2), np.int8),
            "pick": np.zeros((48, 1, 64, 8, 2), np.int8),
            "reverse": np.ones((48, 1, 64, 8), bool),
        }
        for i, t in enumerate(switch):
            if i >= 24 or t == 25:
                z["reverse"][i, :, t:] = False
        y = r.post_change(v, z)
        np.testing.assert_allclose(y[0], 1 / 3)
        np.testing.assert_allclose(y[1], 1)
