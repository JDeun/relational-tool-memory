import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memobitloss_score as p
from test_repair_memogapcheck_score import run


class Test(unittest.TestCase):
    def test_lock(self):
        with patch.dict(p.PINS, {8212: "wrong"}), self.assertRaises(ValueError):
            p.report()

    def test_constant(self):
        h, _, _, _, z, record = run()
        y = {"decisions": np.zeros((2, 2, 8192, 2, 8, 2), bool)}
        score = p.compare(y, h, z, record, 0)
        np.testing.assert_equal(score["delta"][:, :2], 0.0)
        np.testing.assert_equal(score["rows"][:, 0], record["counts"][0, :, 0, 0])
