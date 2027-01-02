import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memofollowblock_run as r
import torch


class Check(unittest.TestCase):
    def test_models_and_inputs(self):
        x = torch.ones((16, 9))

        def score(net, block, m, e, ix, arm):
            return e["x"][ix, 4:6] * m

        with patch.object(r, "score", score):
            y, _ = r.cross(None, None, 2, 3, {"x": x}, np.full((2, 4), 5.0))
        np.testing.assert_array_equal(y[0], [[2, 10], [2, 2], [3, 15]])
        np.testing.assert_array_equal(x.numpy(), 1)

    def test_weights(self):
        m = r.Follow(8)
        raw = {"slot_" + k: t.detach().numpy() for k, t in m.state_dict().items()}
        copy = r.prior_model(8, raw, "cpu")
        np.testing.assert_array_equal(r.fingerprint(m), r.fingerprint(copy))
        self.assertFalse(any(v.requires_grad for v in copy.parameters()))
