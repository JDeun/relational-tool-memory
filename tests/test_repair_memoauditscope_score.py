import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memoauditscope_score as p


def inputs():
    plans = [p.p.plan(i) for i in range(2)]
    rng = np.random.default_rng(7589)
    h = dict(
        actions=rng.integers(2, size=(2, 128, 3, 8, 26)).astype(bool),
        **{k: np.stack([v[k] for v in plans]) for k in plans[0]},
    )
    z = {
        "keep": np.tile(np.arange(8) > 0, (2, 128, 1)),
        "target": rng.integers(2, size=(128, 8)),
        "reply": rng.integers(2, size=(2, 128)),
        "group": np.arange(128) % 16,
    }
    return h, z


class Paired(unittest.TestCase):
    def test_lock(self):
        with patch.dict(p.PINS, {8200: "altered"}), self.assertRaises(ValueError):
            p.report()

    def test_pair(self):
        h, z = inputs()
        a, b = (p.assess(h, z, s) for s in (0, 1))
        np.testing.assert_equal(a["delta"][:, 0], np.zeros(2))
        np.testing.assert_equal(a["hits"][:, :, 2], b["hits"][:, :, 2])
        self.assertEqual(b["hits"].shape, (2, 8192, 5, 26))
