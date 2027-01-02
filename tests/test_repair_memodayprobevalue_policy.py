import unittest

import numpy as np
from rtm_repair_memodayprobevalue_data import design
from rtm_repair_memodayprobevalue_fit import split, terms
from rtm_repair_memodayprobevalue_policy import rollout, top_four


class ProbeValueTest(unittest.TestCase):
    def test_feature_search(self):
        four = (np.arange(16)[:, None] >> np.arange(4)) % 2 * 2 - 1
        h = np.tile(four[:, :2], (1, 4))
        a = np.tile(np.arange(3), (16, 1))
        x = terms(h, a, four[:, 2:])
        for i in range(15):
            self.assertEqual(split(x, x[:, i])["mask"], i + 1)

    def test_ties(self):
        order = np.array([5, 7, 4, 3, 1, 6, 2, 0])
        np.testing.assert_array_equal(
            top_four(np.zeros(8), order), np.isin(np.arange(8), order[:4])
        )

    def test_unseen_third_replies_cannot_change_schedule(self):
        obs = design(3)
        gain = np.tile([1.0, 0.0], (15, 1))
        model = {"gain": gain, "mask": np.array(15), "params": np.array([1.2, 0.5])}
        base = rollout(obs, 1, model)
        obs["corrupt"][:, :, 2] ^= True
        alt = rollout(obs, 1, model)
        np.testing.assert_array_equal(base["selected"], alt["selected"])
        np.testing.assert_array_equal(
            alt["observed"][..., 2], -base["observed"][..., 2]
        )
        self.assertTrue((np.count_nonzero(base["observed"], axis=(2, 3)) == 20).all())
