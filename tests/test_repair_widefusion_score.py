import unittest

import numpy as np
from rtm_repair_widefusion_counts import totals
from rtm_repair_widefusion_score import evaluate


class Expanded(unittest.TestCase):
    def test_scores(self):
        rng = np.random.default_rng(7184)
        i = np.array(list(np.ndindex(8, 2, 8)))
        i[:, 2] %= 2
        bank = rng.integers(-1, 2, (2, 4, 44, 128), dtype=np.int8)
        edits = rng.integers(0, 4, (17, 4, 2, 2, 2, 7, 16), dtype=np.int8)
        edits[..., :5, :] = edits[:1, ..., :5, :]
        parameters = (
            bank,
            edits,
            rng.dirichlet(np.ones(17), (2, 5, 5)),
            i,
            np.array([True, False]),
        )
        r = evaluate(*parameters)
        for k, v in totals(*parameters).items():
            np.testing.assert_allclose(r[k], v, atol=1e-12, rtol=0)
