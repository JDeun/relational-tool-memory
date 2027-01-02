import unittest

import numpy as np
import rtm_repair_memodisplay_policy as p


def example():
    return {
        "logits": np.zeros((4, 8, 1024, 2)),
        "fixedLogits": np.zeros((4, 1024, 2)),
        "off": np.zeros((1024, 2)),
    }


class TestOne(unittest.TestCase):
    def test_no_other_prompt(self):
        r = example()
        r["off"][0, 0] = 5.0
        r["logits"][0, :, 0, 0] = [4, 6, 7, 4, 0, 0, 0, 8]
        r["fixedLogits"][0, 0, 0] = 5.0
        vote = p.policy([r, example()])["vote"]
        np.testing.assert_array_equal(vote[0, 0, 0], [1, -1, -1, 1, 1, 1, 1, 0, 1, -1])
        np.testing.assert_array_equal(vote[:, :, 1:], 0)
        np.testing.assert_array_equal(vote[1], 0)

    def test_threshold(self):
        r = example()
        r["logits"][0, 0, :2, 1] = [1e-12, 2e-12]
        np.testing.assert_array_equal(p.policy([r, r])["vote"][0, 0, :2, 1], [0, -1])
        r["off"][0, 1] = np.nan
        with self.assertRaises(ValueError):
            p.choices(r)

    def test_no_world(self):
        r = example()
        r["logits"] = r["logits"][1:]
        with self.assertRaises(ValueError):
            p.choices(r)
