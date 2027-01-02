import unittest

import numpy as np
import rtm_repair_memocalc_score as s


class Scores(unittest.TestCase):
    def test_ambiguity(self):
        v = np.zeros((2, 64, 2, 4, 9), np.int8)
        v[..., 0] = np.array([1, -1])[:, None]
        v[:, ::4, :, 0, 0] = 1
        r = {"control": np.zeros((24, 4))}
        y = s.evaluate({"vote": v}, [r, r])
        np.testing.assert_array_equal(y["overall"][:, 0, 0], 0.875)
        np.testing.assert_array_equal(y["probeGain"], 0.125)
        np.testing.assert_array_equal(y["verify"], True)
        np.testing.assert_array_equal(y["preserved"], True)
        r["control"][:2, 2] = 1
        np.testing.assert_array_equal(
            s.evaluate({"vote": v}, [r, r])["preserved"], False
        )

    def test_even(self):
        v = np.zeros((2, 64, 2, 4, 9), np.int8)
        r = {"control": np.zeros((24, 4))}
        y = s.evaluate({"vote": v}, [r, r])
        np.testing.assert_array_equal(y["ties"], 1)
        np.testing.assert_array_equal(y["keep"], False)
        np.testing.assert_array_equal(y["againstDirect"], 1)
