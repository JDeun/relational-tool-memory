import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memofollow_run as r
import torch


class Run(unittest.TestCase):
    def test_context(self):
        b = [0, 1, 1, 0, 1]
        self.assertIn("Amount 7", r.format_case(False, "Text", b))
        self.assertIn("연계 서비스 1→0", r.format_case(True, "조건", b))

    def test_actual_flip_and_restore(self):
        x = torch.ones((18, 9))

        def score(net, block, m, e, ix, arm):
            return e["x"][ix, :2].clone()

        with patch.object(r, "score", score):
            y, _ = r.evaluate(None, None, {"slot": None}, {"x": x})
        np.testing.assert_array_equal(y[:, 6, 1], -1)
        np.testing.assert_array_equal(y[:, 0], y[:, -1])
        np.testing.assert_array_equal(x.numpy(), 1)
