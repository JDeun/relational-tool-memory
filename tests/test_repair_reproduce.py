import unittest

import numpy as np
import rtm_repair_reproduce as replay


class Reproduce(unittest.TestCase):
    def test_shape_and_kind(self):
        x = {"k": np.array([1, 2])}
        replay.compare(x, x)
        for y in ({}, {"k": np.array([[1, 2]])}, {"k": np.array([1.0, 2.0])}):
            with self.assertRaises(ValueError):
                replay.compare(x, y)

    def test_discrete_and_float_changes(self):
        for x in (True, 1, 1.0, "Qwen"):
            with self.assertRaises(AssertionError):
                replay.compare(
                    {"k": np.asarray(x)},
                    {
                        "k": np.asarray(
                            {bool: False, int: 2, float: 1.001, str: "Gemma"}[type(x)]
                        )
                    },
                )
        with self.assertRaises(ValueError):
            replay.compare({"k": np.asarray(np.nan)}, {"k": np.asarray(np.nan)})
