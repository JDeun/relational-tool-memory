import unittest

import numpy as np
import rtm_repair_anchorway_data as src
import rtm_repair_anchorway_tools as tools


class Edits(unittest.TestCase):
    def test_same_return_opposite_causes(self):
        _, out = tools.library()
        for b, path, cause, active in np.ndindex(8, 2, 2, 2):
            z = int(not (path != cause and active))
            np.testing.assert_array_equal(
                src.exercise(b, path, cause, active, tools.call),
                out[b, 0, [1, 1, z, 1]],
            )

    def test_invalid_path(self):
        with self.assertRaises(ValueError):
            src.exercise(0, -1, 1, 1, tools.call)

    def test_control_count(self):
        for path in (0, 1):
            for b in range(8):
                total = 0
                for cause, active in np.ndindex(2, 2):
                    row = src.exercise(b, path, cause, active, tools.call)
                    total += (3 + active) * (row[2] != row[0])
                self.assertEqual(total, 4)
