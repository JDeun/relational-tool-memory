import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_silverbirchtern as x


class Observations(unittest.TestCase):
    def test_signs(self):
        y = np.array([1.0, 0.0, -1.0, 1.0, 0.0, -1.0])
        delay = np.array([True, True, False, False, False, True])
        early = x.select("fixed_early", y, delay)
        late = x.select("delay", y, delay)
        np.testing.assert_array_equal(early + late, y)
        self.assertFalse(np.any(early * late))
        np.testing.assert_array_equal(x.select("mask", y, delay), 0.0)

    def test_pair(self):
        a, b, c, d = [x.vector(np.array(k)) for k in [[0, 0], [1, 0], [0, 1], [1, 1]]]
        np.testing.assert_array_equal(d - c - b + a, [[0, 0, 1]])

    def test_same_actions(self):
        seed = 237166001
        model = x.unpack(x.train(seed)["params"])
        for k in (0, 7):
            with patch.object(x.probes, "audit", wraps=x.probes.audit) as actual:
                row = x.trial(seed + 100 * k, k, 128, model)
                self.assertEqual(actual.call_count, len(x.CONTROLS))
            for ea, la, inter, total, _, _ in row["attribution"]:
                np.testing.assert_array_equal(np.add(ea, la) + inter, total)

    def test_keep_general_and_tool(self):
        self.assertEqual(
            x.choose_level(
                [[54, 52, 31, 56, 50], [60, 55, 33, 49, 66], [50, 50, 27, 50, 50]]
            ),
            0,
        )
        self.assertEqual(x.choose_level([[50, 50, 27, 50, 50]] * 3), 2)

    def test_cost(self):
        seed = 237166002
        model = x.unpack(x.train(seed, False)["params"])
        for arm in ("expanded", "delay", "mask", "memory"):
            diag = []
            _item, t = x.episode(seed, 0, 64, *model, arm, True, trace=diag)
            self.assertEqual(len(diag), 11)
            self.assertEqual(len(t), 9)
            self.assertLessEqual(diag[5], diag[6])
