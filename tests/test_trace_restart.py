import unittest

import numpy as np
import rtm_trace_restart_score as score
import rtm_trace_restart_verify as verify


class RestartTests(unittest.TestCase):
    def setUp(self):
        self.r = score.feed.paired(score.feed.data.tools.table())
        self.c = np.zeros((2, 9, 2, 512, 8), dtype=bool)
        self.c[:, :, 1, :, 1:] = True

    def test_response_time_and_pairing(self):
        z = score.calculate(self.c, self.r)
        np.testing.assert_array_equal(z["delta"], 7 / 8)
        np.testing.assert_array_equal(z["late"], 1)
        np.testing.assert_array_equal(z["pass"], True)
        self.assertEqual(
            verify.verify({"prob": 1.0 - self.c, "choice": self.c}, {**self.r, **z}), 0
        )

    def test_leaking_response(self):
        self.c[1, 0, 1, 11, 0] = True
        with self.assertRaisesRegex(ValueError, "before"):
            score.calculate(self.c, self.r)

    def test_bad_history(self):
        z = score.calculate(self.c, self.r)
        self.r["state"][0, 3, 14, 1] ^= 1
        with self.assertRaises(AssertionError):
            verify.verify({"prob": 1.0 - self.c, "choice": self.c}, {**self.r, **z})
