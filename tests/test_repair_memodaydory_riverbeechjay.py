import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_riverbeechjay as x


class TestAction(unittest.TestCase):
    def test_information(self):
        state = np.zeros((2, 3, 2, 2))
        state[0, :, 0, :] = (
            np.array([[0.635, 0.365], [0.635, 0.365], [0.445, 0.555]]) / 3
        )
        self.assertAlmostEqual(x.variance(state), 2 * 0.19**2 / 9)
        self.assertAlmostEqual(x.variance(x.t.start()), 0)

    def test_liveness(self):
        seed = 254166001
        counts = x.m.train(seed, x.z.Clock)
        for k in (1, 3):
            prior = x.z.law(counts[k % 2])
            for event in x.release(seed, 4, k):
                board, _, s, bits, masked = event
                self.assertNotEqual(bits[0], bits[1])
                self.assertEqual(board.options[0].cell, board.options[1].cell)
                with patch.object(s, "second", wraps=s.second) as second:
                    row = x.pull(prior, event, lambda tabs, bits, pool: 2)
                    second.assert_called_once_with("same", 2)
                self.assertFalse(s.done)
                if masked[2] == 0:
                    self.assertTrue(np.array_equal(*row[3]))
        seed = 254166001
        paths = [
            x.reader(x.policy(seed, 4, 6, counts, style), tag)
            for style, tag in ((1, "memory"), (0, "analytic"), (-1, "reverse"))
        ]
        result = x.compare(paths, x.ARMS, "analytic", seed, 6)
        self.assertEqual(result["diag"]["revision"], 3)
        self.assertEqual(result["scores"]["memory"], result["scores"]["direct"])
