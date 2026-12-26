import unittest

import numpy as np
import rtm_repair_memotwocross_data as data
import rtm_repair_memotwocross_policy as policy


class CrossTest(unittest.TestCase):
    def test_deduplication_retains_each_active_counterfactual(self):
        access = np.full((2, 4, 888, 3), -1, dtype=np.int64)
        access[:, :, 3] = [22, 23, 22]
        access[:, :, 5] = [22, 22, 22]
        log = {
            "access": access,
            "h": np.full((*access.shape, 8), 2),
            "item": np.full(768, 6),
            "best": np.zeros((*access.shape, 4), int),
        }
        keys, index, _ = data.compress(access[0])
        self.assertEqual(len(keys), 12)
        self.assertTrue((index[:, 3, 0] == index[:, 3, 2]).all())
        self.assertTrue((index[:, 3, 0] != index[:, 5, 0]).all())
        logits = np.zeros((12, 5, 4))
        live = logits[:, :2].copy()
        live[:, :, 1] = 1
        fake = {"keys": keys, "index": index, "logits": logits, "live": live}
        result = policy.forecasts(log, [fake, fake])
        np.testing.assert_array_equal(
            result["choice"][0, 0, 3, 0], [1, 1, 0, 0, 0, 0, 2]
        )
        self.assertTrue((result["choice"][access < 0] == -1).all())
        access[1, 0, 3, 1] = -1
        with self.assertRaises(ValueError):
            data.compress(access[1])
