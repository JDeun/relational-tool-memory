import unittest

import numpy as np
from rtm_repair_memodaybinarycap_score import outcomes


class Bound(unittest.TestCase):
    def test_same_gate_and_opposite_twin(self):
        answers = np.zeros((2, 2, 9, 16, 16), bool)
        answers[0, 0, 1, 3, 0] = True
        labels = np.zeros((16, 16, 2), int)
        labels[3, 0, 0] = 1
        truth = np.ones((3, 2, 32))
        truth[:, 1] = -1
        tick = np.ones((2, 3, 2, 32), int)
        tick[1, :, 1] = 7
        wins, losses = outcomes(answers, labels, tick, truth)
        np.testing.assert_array_equal(wins, [[6, 6], [0, 0]])
        np.testing.assert_array_equal(losses, [[6, 0], [0, 0]])
        tick[0, 0, 0, 0] = 9
        with self.assertRaises(ValueError):
            outcomes(answers, labels, tick, truth)
