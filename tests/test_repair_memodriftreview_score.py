import unittest

import numpy as np
from rtm_repair_memodriftreview_policy import generate
from rtm_repair_memodriftreview_score import repair


class TestRevision(unittest.TestCase):
    def test_invisible(self):
        i, x, e, f = generate(8)
        old = np.zeros((1024, 4), int)
        bits = (x >> [1, 0, 1, 0]) & 1
        h = {
            "initial": i,
            "error": e,
            "obs": f ^ bits,
            "pick": old,
            "old": old,
            "archive": bits,
        }
        a = repair(h)
        h["archive"][:, 1:] ^= 1
        b = repair(h)
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x, y)
