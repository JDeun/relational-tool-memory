import unittest

import numpy as np
from rtm_repair_memodaydual_verify import diagnostics


class CandidateTest(unittest.TestCase):
    def test_two_candidate_mask_is_post_hoc(self):
        shape = (3, 256, 32, 8)
        x = np.zeros(shape, dtype=np.float32)
        pair = np.stack([np.arange(32) % 8, (np.arange(32) + 1) % 8], axis=-1)
        v = np.arange(8, dtype=np.float32) + x
        raw = {
            "dual_logits": np.stack([v, 2 * v, x], axis=1),
            "dual_noEpisode": v,
            "dual_noRelation": 2 * v,
            "logits": np.stack([v, v, x, x], axis=1),
            "dual_direction": np.zeros((3, 3, 256, 8)),
        }
        raw["dual_direction"][:, 0, ::2, 2] = 1
        chosen, pc, margin = diagnostics(raw, pair)
        self.assertEqual(chosen.shape, (3, 7, 256, 32))
        np.testing.assert_array_equal(chosen[0, 3, 0], pair.max(1))
        np.testing.assert_array_equal(chosen[0, 5, 0], pair.min(1))
        np.testing.assert_allclose(pc, 1)
        np.testing.assert_allclose(margin, 2 * np.abs(pair[:, 0] - pair[:, 1]).mean())
        np.testing.assert_array_equal(raw["dual_logits"][:, 0], v)
