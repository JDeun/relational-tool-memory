import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memogapcheck_score as r
from test_repair_memogapcheck_policy import sample


def run():
    h, d, x, a = sample()
    rng = np.random.default_rng(41)
    z = {
        "keep": np.tile(np.arange(8) > 0, (2, 128, 1)),
        "target": rng.integers(2, size=(128, 8)),
        "reply": rng.integers(2, size=(2, 128)),
        "group": np.arange(128) // 8,
    }
    out = [r.score(h, z, s) for s in (0, 1)]
    return h, d, x, a, z, {k: np.stack([row[k] for row in out]) for k in out[0]}


class Score(unittest.TestCase):
    def test_order(self):
        with patch.dict(r.PINS, {8209: "changed"}), self.assertRaises(ValueError):
            r.report()

    def test_from_prior(self):
        h, _d, _x, a, z, out = run()
        for i in (0, 1):
            rows = h["order"][i]
            keep = z["keep"][0, rows]
            baseline = a["actions"][rows, 0, :, 7]
            np.testing.assert_equal(
                ((baseline == z["target"][rows]) & keep).sum(1),
                out["hits"][i, 0, :, 2, 0],
            )
