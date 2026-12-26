import unittest

import numpy as np
import rtm_repair_forward_policy as p


class Freeze(unittest.TestCase):
    def test_blind(self):
        d = p.io.load(p.src.DEST, p.PINS[7369])
        rng = np.random.default_rng(7372)
        x = {
            "logits": rng.normal(size=(31, 128, 2, 2)),
            "hidden": rng.normal(size=(128, 2, 5, 4)).astype(np.float32),
        }
        first = p.bank(d, x)
        self.assertEqual(first.shape, (4, 2, 128, 252))
        d["index"][:, 2] ^= 1
        d.pop("truth")
        d.pop("ticket")
        d.pop("observed")
        np.testing.assert_array_equal(first, p.bank(d, x))
        x["logits"][1:] *= -1
        np.testing.assert_array_equal(first[..., 6:], p.bank(d, x)[..., 6:])
        np.testing.assert_array_equal(first[:, 0, :, :4], first[:, 1, :, :4])
        np.testing.assert_array_equal(first[0, :, :, 251], first[3, :, :, 251])
        d["mass"][3, 0, 0, 0] += 1
        with self.assertRaises(ValueError):
            p.bank(d, x)
        x["logits"] = x["logits"][:30]
        with self.assertRaises(ValueError):
            p.bank(d, x)
