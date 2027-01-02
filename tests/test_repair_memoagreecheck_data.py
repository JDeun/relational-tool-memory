import unittest

import numpy as np
import rtm_repair_memoagreecheck_data as p
import rtm_repair_memoagreecheck_en as en
import rtm_repair_memoagreecheck_ko as ko


class Public(unittest.TestCase):
    def test_blind(self):
        a = {
            "conditions": np.array([str(i) for i in range(256)]),
            "bits": np.zeros((256, 8, 5), int),
            "steps": np.tile(np.arange(1024), 2).reshape(128, 16),
            "train": np.zeros((128, 8), int),
            "general": np.arange(120),
            "language": np.tile(np.arange(128) // 64, 2),
            "group": np.tile(np.arange(128) // 8, 2),
            "kind": np.arange(256) % 8,
            "target": "hidden",
        }
        v = p.update(a, a, en.TEST, ko.TEST)
        self.assertEqual(
            set(v), {"conditions", "bits", "steps", "train", "general", "language"}
        )
        self.assertEqual(len(set(v["conditions"])), 256)
        self.assertEqual(a["conditions"][-1], "255")
        for x, h in zip(v["conditions"][128:], v["language"][128:], strict=True):
            self.assertIn(x, np.asarray(ko.TEST if h else en.TEST).ravel())
        with self.assertRaises(ValueError):
            p.update(a, v, en.TEST, ko.TEST)
