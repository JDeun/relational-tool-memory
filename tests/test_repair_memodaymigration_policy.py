import unittest

import numpy as np
import rtm_repair_memodaymigration_data as data
import rtm_repair_memodaymigration_policy as p
from rtm_repair_memodaymigration_score import summarize
from rtm_repair_memodaymigration_verify import verify


class Response(unittest.TestCase):
    def test_joint(self):
        h = np.zeros((1, 64, 2, 3), dtype=np.int64)
        mask = np.tile([1, 1, 1, 1, 0, 0, 0, 0], 8)
        m, i = p.priors(h, mask)
        for prior in (m, i):
            self.assertTrue(
                np.allclose(prior @ p.BITS, np.where(mask[:8], 0.5, 16 / 17))
            )
        joint = p.BITS[:, 0] * p.BITS[:, 1]
        self.assertGreater(float((m @ joint)[0, 0]), 0.25)
        np.testing.assert_allclose(i @ joint, 0.25)

    def test_queries(self):
        obs = data.design(3, 13, 14, 15)
        rows = p.execute(obs)
        np.testing.assert_array_equal(
            rows["actions"][:, :, 3], rows["actions"][:, :, 6]
        )
        np.testing.assert_array_equal(
            rows["observed"][:, :, 0], rows["observed"][:, :, 1]
        )
        np.testing.assert_array_equal(
            rows["trees"][:, :, :, 0][None].repeat(3, axis=0), rows["actions"][..., 0]
        )
        self.assertTrue(np.all(obs["corrupt"].sum((1, 2)) == 6))

    def test_score_replay(self):
        rng = np.random.default_rng(7)
        prob = rng.random((3, 128, 7, 64))
        lock = {
            "pred": (prob > 0.5).astype(int),
            "prob": prob,
            "actions": rng.integers(8, size=(3, 128, 7, 8, 3)),
        }
        truth = {"source": rng.integers(2, size=(3, 128, 64))}
        obs = {"changed": rng.integers(2, size=(128, 64))}
        verify(obs, lock, truth, summarize(obs, lock, truth))
