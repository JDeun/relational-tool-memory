import unittest

import numpy as np
from rtm_repair_memolane_policy import validate


class Inputs(unittest.TestCase):
    def test_receipt_visibility(self):
        tok = np.zeros((32, 2, 2, 5), int)
        tok[:, :, 0, 2] = 2
        tok[1::2, :, 1, 2] = 1
        fresh = np.arange(32) % 2
        size = (32, 2, 3)
        y = {
            "tokens": tok,
            "symbols": np.arange(3),
            "generated": np.zeros((*size, 20), int),
            "suffix": np.full(size, "q"),
            "length": np.full(size, 20),
            "first": np.zeros(size, int),
            "contrast": np.zeros((16, 2, 3)),
            "restore": np.zeros((32, 2)),
            "position": np.full((32, 2), 2),
            "block": np.array(5),
            "secondsByTask": np.zeros((2, 3)),
            "movement": np.ones((32, 2)),
        }
        validate(y, fresh)
        with self.assertRaises(ValueError):
            validate(y, 1 - fresh)
        y["generated"][1, 1, 0, 2] = 1
        with self.assertRaises(AssertionError):
            validate(y, fresh)
        y["generated"][1, 1, 0, 2] = 0
        y["tokens"][0, 0, 1, 3] = 1
        with self.assertRaises(AssertionError):
            validate(y, fresh)
