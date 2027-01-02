import unittest

import numpy as np
from rtm_repair_channelsplit_policy import orientation, predict, vote
from rtm_repair_channelsplit_score import evaluate
from rtm_repair_channelsplit_verify import compare


class CrossCheck(unittest.TestCase):
    def test_all_orders(self):
        rng = np.random.default_rng(7179)
        i = np.array(list(np.ndindex(8, 2, 8)))
        i[:, 2] %= 2
        gram = np.tile(np.eye(4), (16, 4, 1, 1))
        x = rng.normal(size=(4, 128))
        beta = rng.normal(size=20)
        u = np.sign(x[1])
        ev = np.repeat(orientation(gram), 8, axis=0)
        terms = np.hstack([x.T, vote(x.T), ev * np.tile(x.T, (1, 3))])
        parts, sub, c, weak = predict(
            gram, beta, i[:, :2], x, u, np.tanh(terms @ beta / 2)
        )
        result = evaluate(c, sub, weak, i)
        self.assertLess(compare(parts, x, u, i, c, sub, weak, result), 1e-12)
        result["mean"][3] += 0.1
        with self.assertRaisesRegex(ValueError, "comparison"):
            compare(parts, x, u, i, c, sub, weak, result)
