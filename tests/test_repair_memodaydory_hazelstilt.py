import unittest

import numpy as np
import rtm_repair_memodaydory_hazelstilt as h


class Paired(unittest.TestCase):
    def test_vector_and_items(self):
        a = np.array([3, 5, 1])
        self.assertEqual(h.count([a, a, np.array([3, 4, 1])]), [3, 2, 1, 9, 4, 5, 6])

    def test_conflicting_objectives(self):
        a, b = np.array([-0.1, 0.9]), np.array([0.1, 0.1])
        x = h.decide(
            [[[-((a - 1) ** 2).sum(), 1, 1, 3], [-((b - 1) ** 2).sum(), 2, 2, 4]]], [1]
        )
        self.assertEqual(list(x["rules"].values()), ["up", "down", "down", "down"])
        self.assertAlmostEqual(x["margin"][0], 0.4)

    def test_tie(self):
        for signs, rule in (([1, 1], "down"), ([-1, 1], "up"), ([-1, -1], "up")):
            x = h.decide(np.zeros((2, 2, 4)), signs)
            self.assertEqual(set(x["rules"].values()), {rule})
            self.assertTrue(all(x["ties"]))

    def test_orient(self):
        v = [[[0, 0, 2, 2], [0, 0, 1, 3]], [[0, 0, 0, 1], [0, 0, 1, 1]]]
        x = h.decide(v, [1, -1])
        self.assertEqual((x["early"], x["later"]), (2, -3))
        self.assertEqual(x["margin"][-1], -1)
        self.assertEqual(x["strata"], [0, -1])

    def test_gradient_boundary(self):
        from unittest.mock import patch

        def prep(*args):
            self.assertTrue(h.torch.is_grad_enabled())
            return None, None

        def fit(*args):
            self.assertFalse(h.torch.is_grad_enabled())
            return {"calibration": 0}

        with (
            patch.object(h.base.live, "prepare", prep),
            patch.object(h, "train", fit),
            h.torch.no_grad(),
        ):
            self.assertEqual(h.study(), [0] * 4)
