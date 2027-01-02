import unittest

import numpy as np
import rtm_repair_memodaynewexit_score as s
from rtm_repair_memodaynewexit_verify import verify
from test_repair_memodaybudgetexit_verify import sample


class Scoring(unittest.TestCase):
    def test_flip_location_and_recount(self):
        raw = [sample(), sample()]
        ids = np.arange(64)
        ep = {"group": ids % 3, "choice": ids % 2}
        truth = {
            "target": np.ones((64, 4), dtype=np.int64),
            "source": (ids % 2) ^ (ids >= 40),
        }
        lock = {"pred": np.ones((2, 5, 64, 4), dtype=np.int64)}
        lock["pred"][0, 1, 0, 2] = 0
        lock["pred"][1, 3, 63, 3] = 0
        for r in raw:
            r["early"][:] = 0
        with self.assertRaises(ValueError):
            s.summarize(raw, ep, lock, truth)
        raw[0]["early"][3, 0, 2] = 1
        raw[1]["early"][3, 63, 3] = 1
        score = s.summarize(raw, ep, lock, truth)
        np.testing.assert_array_equal(score["flips"], [[1, 0], [0, 1]])
        np.testing.assert_array_equal(score["earlyRightWrong"], [[1, 0], [0, 1]])
        verify(raw, ep, lock, truth, score)
