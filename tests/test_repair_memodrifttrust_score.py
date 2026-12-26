import unittest

import numpy as np
from rtm_repair_memodrifttrust_filter import infer
from rtm_repair_memodrifttrust_policy import generate


class NoGroupClue(unittest.TestCase):
    def test_split(self):
        i, s, _, flag, f = generate(25)
        b = (s >> (1 - np.arange(24) % 2)) & 1
        r = np.where(np.arange(24) % 6 == 0, b, -1)
        inputs = (i, b ^ f, flag, r)
        original = infer(*inputs)
        shuffled = infer(*(x[::-1] for x in inputs))
        for k in original:
            np.testing.assert_array_equal(original[k], shuffled[k][::-1])
        altered = r.copy()
        altered[:, :, 6] ^= 1
        update = infer(i, b ^ f, flag, altered)
        np.testing.assert_array_equal(
            original["paths"][:, :, :7], update["paths"][:, :, :7]
        )
        np.testing.assert_array_equal(
            original["paths"][..., 4], update["paths"][..., 4]
        )
