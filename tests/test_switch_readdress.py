import unittest

import numpy as np
import test_switch_qwen
import torch
from switch_readdress import compare, routes
from switch_slots import Slots


class TestTransfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_switch_qwen.ReadTests.setUpClass()
        cls.base = test_switch_qwen.ReadTests.reader
        cls.slots = Slots(cls.base)

    def test_swap_keys_only(self):
        frozen, aligned, wrong = dict(routes(self.base, self.slots)).values()
        torch.testing.assert_close(frozen.keys, aligned.keys)
        torch.testing.assert_close(
            aligned.alpha[:, :, [2, 3, 0, 1]], wrong.alpha, atol=2e-5, rtol=2e-5
        )
        self.assertIs(frozen.basis, wrong.basis)

    def test_identical_queries(self):
        rng = np.random.default_rng(490601001)
        z = rng.normal(size=(4, 4, 8))
        q = rng.integers(8, size=(4, 4, 2))
        info = compare(self.base, self.slots, {"x": (z, q)})
        a, b = [info[p]["out"]["x"] for p in ("frozen", "remap")]
        np.testing.assert_array_equal(a["native"], b["native"])
        self.assertEqual(b["disagree"], 0)
