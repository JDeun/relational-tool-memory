import unittest

import numpy as np
import rtm_repair_memodayroutecost_measure as data
import rtm_repair_memodayroutecost_score as score
import rtm_repair_memodayroutecost_verify as verify


class CostRerouteTest(unittest.TestCase):
    def test_counter_and_control(self):
        order = data.schedule()
        size = []
        ticks = np.zeros((15, 40, 2, 3), dtype=np.int64)
        for r, seq in enumerate(order):
            for i, j in enumerate(seq):
                ticks[r, j] = (r * 40 + i) * 10000 + np.array(
                    [0, 2, [130, 122, 99, 101, 12][j % 5]]
                )
        for _, h, arm in np.ndindex(2, 4, 5):
            memory = 256
            if arm != 4:
                memory = (
                    270400
                    + (262144 if arm % 2 == 0 else 256)
                    + (2048 * 2**h if arm // 2 == 0 else 1280)
                )
            size.append(memory)
        raw = {
            "ticks": ticks,
            "order": order,
            "size": np.tile(size, (15, 1)),
            "checks": np.zeros((15, 40, 2)),
            "before": [524288, 512, 8192],
        }
        policy = {
            "initial": np.full((3, 64, 4), -1),
            "pred": np.zeros((3, 4, 9, 64, 4)),
        }
        hits = (policy["pred"] == data.source.labels()).sum((-1, -2))
        v = score.summarize(raw, policy, hits)
        self.assertTrue(verify.verify(raw, v, policy)["valid"])
        self.assertTrue(v["faster"])
        self.assertFalse(v["internal"])
        raw["checks"][8, 19, 0] = 1
        v = score.summarize(raw, policy, hits)
        self.assertFalse(verify.verify(raw, v, policy)["valid"])
        self.assertFalse(v["faster"])
        ticks[1, 3, 0, -1] = 0
        with self.assertRaises(ValueError):
            score.summarize(raw, policy, hits)
