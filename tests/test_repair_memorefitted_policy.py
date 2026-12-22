import unittest

import numpy as np
import rtm_repair_memorefitted_policy as p


class RefitTest(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((3, 4, 1024, 2, 3))
        self.x[..., 1] = 1 - 2 * (p.src.WORLDS[:, None, :] ^ p.src.ROWS[None, :, 2:4])

    def test_directions(self):
        z = p.policy(self.x, self.x, self.x)
        np.testing.assert_array_equal(
            z["vote"], np.broadcast_to(p.target()[None, :, :, None], z["vote"].shape)
        )
        self.assertTrue(np.all(z["joint"][:, 1, 1] > 0))
        self.assertTrue(np.all(z["side"][:, 1] > 0))
        self.assertFalse(z["joint"][:, 0].any())
        blank = p.policy(self.x, self.x, self.x * 0)
        self.assertFalse(blank["vote"].any())
        np.testing.assert_array_equal(z["side"], blank["side"])

    def test_bad(self):
        with self.assertRaises(ValueError):
            p.policy(self.x, self.x, self.x[:, :3])
        self.x[0, 1, 10, 1, 2] = np.nan
        with self.assertRaises(ValueError):
            p.policy(self.x, self.x, self.x)

    def test_plain(self):
        d = {
            "testPhi": np.ones((64, 2, 2, 2, 4)),
            "oldPhi": np.zeros(2),
            "baseWidth": 1,
        }
        r = {"signals": np.zeros((4, 1024, 2, 6))}
        self.assertFalse(p.evidence(d, [r, r]).any())
        d["testPhi"][0, 1, 1, 1, 0] = 0
        with self.assertRaises(AssertionError):
            p.evidence(d, [r, r])
