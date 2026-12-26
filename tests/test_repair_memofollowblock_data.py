import unittest

import numpy as np
import rtm_repair_memofollowblock_data as p


class Replacement(unittest.TestCase):
    def test_only_training_groups(self):
        d = {
            "bits": np.zeros((256, 8, 5), int),
            "train": np.zeros((128, 8), int),
            "steps": np.tile(np.arange(1024), (2, 1)).reshape(-1, 16),
            "conditions": np.arange(256).astype(str),
            "language": np.zeros(256),
            "general": np.arange(120),
            "kind": np.tile(np.arange(8), 32),
            "group": np.repeat(np.arange(32) % 16, 8),
        }
        words = np.arange(512, 640).astype(str).reshape(16, 8)
        v = p.public(p.update(d, words[:8], words[8:]))
        np.testing.assert_array_equal(v["conditions"][128:], words.ravel())
        np.testing.assert_array_equal(v["trainGroup"], d["group"][:128])
        self.assertNotIn("group", v)
        with self.assertRaises(ValueError):
            p.update(d, np.arange(64).astype(str).reshape(8, 8), words[8:])
