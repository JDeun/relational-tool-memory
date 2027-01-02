"""R3154. Test both correction directions and reproduce aggregate additivity."""

import json
import unittest

import numpy as np
import rtm_carry_online_current_increment_signed_score as test


class Signed(unittest.TestCase):
    def test_directions(self):
        x = np.zeros((1, 9, 64, 10))
        x[..., 3:, 0] = 1.0
        live = x[..., 0] > 0
        z = np.ones((1, 9, 13, 5))
        theta = np.zeros((13, 5, 10))
        theta[:4, 0, 0] = [1.0, -1.0, 0.25, -0.25]
        b = np.full((1, 9, 64), 0.2)
        f = np.full_like(b, 0.8)
        b[:, :, 20:], f[:, :, 20:] = 0.8, 0.2
        p = np.full_like(b, 0.5)
        both, up, down = test.signed.outputs(x, z, theta, p, b, f, live)
        np.testing.assert_allclose(both[:4, 0, 0, 3], [0.8, 0.2, 0.65, 0.35])
        np.testing.assert_allclose(both[:4, 0, 0, 20], [0.2, 0.8, 0.35, 0.65])
        np.testing.assert_allclose(up[:4, 0, 0, 20], [0.2, 0.5, 0.35, 0.5])
        np.testing.assert_allclose(down[:4, 0, 0, 20], [0.5, 0.8, 0.5, 0.65])
        self.assertFalse((both - p)[..., :3].any())

    def test_total(self):
        for file in [
            test.SOURCE,
            test.SOURCE.with_name("rtm-autoresearch-3154-signed-score.json"),
        ]:
            record = json.loads(file.read_text())["results"]
            whole, up, down = [record[k]["rows"] for k in test.signed.MODES]
            for tag, v in whole.items():
                for n, gain in v.items():
                    self.assertAlmostEqual(
                        gain - v["start"],
                        up[tag][n] + down[tag][n] - 2 * v["start"],
                        places=13,
                    )


if __name__ == "__main__":
    unittest.main()
