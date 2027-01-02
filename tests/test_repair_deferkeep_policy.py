import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_deferkeep_policy as p
from rtm_repair_deferkeep_policy import choices, commit


class Persist(unittest.TestCase):
    def setUp(self):
        self.past = {
            "q": np.tile([0.5, 0.51], (4, 8)),
            "state": np.broadcast_to(
                np.arange(4)[:, None, None, None, None], (4, 2, 2, 11, 16)
            ).copy(),
        }
        self.past["state"][:, :, :, 8] = 7
        self.past["state"][:, :, :, 9] = 8

    def test_no_live_write(self):
        s = commit(self.past)
        np.testing.assert_array_equal(s[:, :, :, 11], s[:, :, :, 0])
        self.assertTrue((s[:, :, :, 12, ::2] == 7).all())
        self.assertTrue((s[:, :, :, 13, ::2] == 8).all())
        for col in (12, 13):
            np.testing.assert_array_equal(s[:, :, :, col, 1::2], s[:, :, :, 0, 1::2])

    def test_routes(self):
        route = np.tile(list(np.ndindex(8, 2)), (8, 1))
        fixed = {
            "choice": np.ones((2, 55, 128), np.int8),
            "residual": np.zeros((2, 8, 128), np.int8),
            "late": -np.ones((2, 8, 128), np.int8),
        }
        with patch.object(
            p.first.old, "readers", return_value=np.zeros((2, 9, 23, 128), np.int8)
        ):
            result = choices(fixed, commit(self.past), route)
            self.assertTrue((result[:, :, :, :, 13, 23:, ::2] == 1).all())
            self.assertTrue((result[:, :, :, :, 12, 24] == -1).all())
            with self.assertRaises(ValueError):
                choices(fixed, commit(self.past), np.zeros_like(route))
        self.past["state"][0, 0, 0, 0, 3] = 2
        with self.assertRaises(ValueError):
            commit(self.past)
