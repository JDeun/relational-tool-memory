import unittest

import numpy as np
import rtm_repair_breakpoint_policy as p


class Path(unittest.TestCase):
    def test_visibility(self):
        state = np.broadcast_to(
            np.arange(4)[None, None, :, None, None, None, None], (7, 17, 4, 2, 2, 2, 16)
        ).copy()
        f = {
            "state": state,
            "calls": np.zeros_like(state),
            "raw": np.ones((7, 2, 4, 128, 85), np.int8),
        }
        p.append([f])
        state[0, 1, 1, 0, 1, 1, 3] = 3
        for calls in (0, 1):
            f["calls"].fill(calls)
            with self.assertRaises(ValueError):
                p.append([f])
        f["calls"].fill(2)
        p.append([f])
        f["raw"][2, 1, 2, 3, 0] = -1
        with self.assertRaises(ValueError):
            p.append([f])

    def test_model_before_orientation(self):
        votes = np.arange(2 * 9 * 128).reshape(2, 9, 128, 1)
        bank = np.empty((2, 4, 128, 3))
        for i in range(4):
            bank[:, i] = votes[:, [0, 1 + i, 5 + i]].squeeze(-1).swapaxes(1, 2)
        p.align(bank, votes)
        with self.assertRaises(AssertionError):
            p.align(bank[::-1], votes)
