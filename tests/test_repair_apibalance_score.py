import unittest

import numpy as np
import rtm_repair_apibalance_score as s


class Split(unittest.TestCase):
    def test_shift(self):
        lang = np.tile(np.repeat([0, 1], 16), (16, 1))
        low = np.broadcast_to(np.arange(32) < 8, (2, 2, 16, 32))
        y = np.stack([np.zeros_like(low), low, ~low, np.full(low.shape, 0.25), low], -1)
        scores = s.scoring(y, lang, np.array([0.5]))
        scores["scores"] = y
        selected = np.broadcast_to(np.arange(32) % 16 < 4, low.shape)
        r = s.evaluate(
            {
                "counts": np.tile([8, 0], (2, 2, 16, 1)),
                "language": lang,
                "selected": selected,
            },
            scores,
        )
        self.assertTrue(r["repair"].all())
        np.testing.assert_allclose(r["ranking"], 0)
        np.testing.assert_allclose(r["allocation"][0, 0], [0.25, -0.25])
        np.testing.assert_allclose(r["mean"], 0.25)
