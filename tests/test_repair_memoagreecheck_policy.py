import unittest

import numpy as np
import rtm_repair_memoagreecheck_policy as p
from test_repair_memodispute_policy import synthetic as initial


def synthetic():
    v, x, m = initial()
    x["index"], x["chosen"] = p.pick(x["emb"], v["bits"], v["train"], x["choice"])
    x["paths"] = np.array(["mean0", *x["paths"][1:], "mean1"])
    x["timing"] = np.ones(16)
    x["logits"][:, 1, 6] += np.array([2, 0])
    return v, x, m


class Policy(unittest.TestCase):
    def test_paths(self):
        v, x, m = synthetic()
        y = p.decode(v, x, m)
        self.assertTrue(y["restored"])
        self.assertEqual(y["actions"].shape, (128, 2, 8, 33))
        x["index"][0, 1] += 1
        with self.assertRaises(AssertionError):
            p.decode(v, x, m)

    def test_shared(self):
        v, x, m = synthetic()
        x["logits"][8, 1, 7, 0] += 1
        with self.assertRaises(AssertionError):
            p.decode(v, x, m)
