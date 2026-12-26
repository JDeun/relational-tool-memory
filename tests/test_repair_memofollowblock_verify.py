import unittest

import numpy as np
from rtm_repair_memofollowblock_verify import en, ko, verify_text


class Text(unittest.TestCase):
    def test_swap_roles(self):
        old = {
            "group": np.repeat(np.arange(32) % 16, 8),
            "kind": np.tile(np.arange(8), 32),
            "conditions": np.arange(256).astype(str),
        }
        d = old.copy()
        d["conditions"] = np.concatenate(
            (old["conditions"][:128], np.array([*en.TEST, *ko.TEST]).ravel())
        )
        verify_text(old, d)
        d["conditions"][[130, 132]] = d["conditions"][[132, 130]]
        with self.assertRaises(AssertionError):
            verify_text(old, d)
