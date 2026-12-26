import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodispute_run as r
import torch


class Prediction(unittest.TestCase):
    def test_pairing(self):
        x = torch.ones(32, 9)
        z = torch.arange(32 * 4 * 4).reshape(32, 4, 4).float()

        def score(net, block, m, e, ix, arm):
            return e["x"][ix, 5:7] * m

        with patch.object(r, "score", score):
            a = r.predict(
                None, None, {"slot": 1, "amount": 2, "external": 3}, {"x": x}, z
            )
        self.assertEqual(a["logits"].shape, (32, 2, 9, 2))
        self.assertEqual(len(a["paths"]), 15)
        for bit in (0, 1):
            h = a["logits"][:, bit]
            for j in range(3):
                np.testing.assert_array_equal(
                    h[:, j], z[:, bit + 1, :2].numpy() * (j + 1)
                )
            np.testing.assert_equal(h[:, 0], h[:, 5])
            np.testing.assert_array_equal(h[:, 6], z[:, 0, :2])
            np.testing.assert_array_equal(h[:, 7], z[:, 3, :2])

    def test_reload(self):
        for key in ("slot", "amount", "external"):
            m = r.Follow(8, amount_only=key == "amount")
            tensors = {key + "_" + k: t.numpy() for k, t in m.state_dict().items()}
            new = r.load_model(8, tensors, key, "cpu")
            self.assertFalse(any(v.requires_grad for v in new.parameters()))
            self.assertEqual(new.amount_only, m.amount_only)
            np.testing.assert_array_equal(r.fingerprint(m), r.fingerprint(new))
