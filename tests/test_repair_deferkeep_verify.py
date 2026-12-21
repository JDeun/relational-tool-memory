import unittest

import numpy as np
from rtm_repair_deferkeep_score import immediate, p
from rtm_repair_deferkeep_verify import split


class Decomposition(unittest.TestCase):
    def test_isolated_credit(self):
        idx = np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0)
        d = np.ones((2, 4, 2, 2, 11, 23, 128), np.int8)
        live = np.zeros((4, 2, 2, 11, 128), bool)
        states = np.broadcast_to(
            np.arange(4)[:, None, None, None, None], (4, 2, 2, 11, 16)
        ).copy()
        live[:, :, :, 10, ::8] = True
        d[:, :, :, 1, 10, :, ::8] = -1
        d[:, :, :, :, 4, :, 2::8] = -1
        past = {
            "state": states,
            "decision": d,
            "live": live,
            "mix": p.first.old.old.old.MIX,
            "noise": p.first.old.old.NOISE,
        }
        mean, credit = split(past, idx)
        np.testing.assert_array_equal(
            credit, immediate(past, idx, [*range(11), 10, 10, 10])
        )
        np.testing.assert_allclose(credit.sum(-1), mean - mean[:, :, :, :1], atol=1e-15)
        d[0, 0, 0, 0, 10, 2, 1] = -1
        with self.assertRaisesRegex(ValueError, "Shared"):
            split(past, idx)
        live[:, :, :, 10, 1] = True
        with self.assertRaisesRegex(ValueError, "Unbudgeted"):
            split(past, idx)
