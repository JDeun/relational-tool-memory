import unittest

import numpy as np
import rtm_repair_memojoin_data as p


class TestJoint(unittest.TestCase):
    def test_balance(self):
        self.assertEqual(p.ROWS.shape, (512, 5))
        for _, _, l, r, v in p.ROWS:
            y = np.array([a ^ b ^ l ^ r ^ v for a, b in p.WORLDS]).reshape(2, 2)
            self.assertEqual(y.sum(), 2)
            for j in (0, 1):
                np.testing.assert_array_equal(y.sum(j), 1)

    def test_options(self):
        q = np.asarray([[["qL", "opA", "opB"], ["qR", "opC", "opD"]]])
        for l, r, v in np.ndindex(2, 2, 2):
            s = p.prompt(q, (0, 0, l, r, v))
            self.assertIn("1. " + ("opB" if l else "opA"), s)
            self.assertIn("1. " + ("opD" if r else "opC"), s)
            self.assertIn("A. " + ("Different" if v else "Same"), s)

    def test_train(self):
        old = {"runs": np.arange(32 * 3 * 3).reshape(32, 3, 3)}
        z, rows = p.training(old)
        np.testing.assert_array_equal(z[2, 0], old["runs"][2, [0, 2]])
        np.testing.assert_array_equal(z[2, 1], old["runs"][3, [1, 2]])
        self.assertEqual(rows.shape, (128, 5))

    def test_panel(self):
        names, runs = p.panel(p.factories(), [])
        self.assertEqual(runs.shape, (32, 2, 2, 3))
        self.assertEqual(len(names), 32)
        with self.assertRaises(ValueError):
            p.panel(p.factories(), [{"runs": runs.reshape(32, 4, 3)}])
