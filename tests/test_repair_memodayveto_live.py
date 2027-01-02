"""Check the R8496 wrapper and its interfaces to the independent replays."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from rtm_repair_memodayveto_live import _WEIGHTS, checks


class VetoLive(unittest.TestCase):
    def setUp(self):
        n = 8192
        selected = np.arange(n) // 64 % 4 == np.arange(3)[:, None]
        self.public = {
            "selected": selected,
            "item": np.full(n, 4),
            "h": np.full((n, 8), 2),
            "previous": np.where(np.arange(n) % 64 == 0, -1, 2),
            "gate": np.zeros(n),
        }
        shapes = {
            "slots": (2, 128, 64, 4, 11),
            "states": (3, 3, n, 16),
            "codes": (3, 12, n, 16),
            "logits": (3, n, 22, 4),
            "live": (3, 120, 2, 4),
            "norm": (3, 120, 2),
            "control": (3, 120, 4),
            "prefix": (3, 128, 32, 4),
            "wrong": (3, n, 4),
            "restored": (3, n, 4),
        }
        raw = self.raw = {
            key: np.zeros(shape, np.float32) for key, shape in shapes.items()
        }
        raw["sample"] = np.flatnonzero(selected[0])[:120]
        raw["decision"] = np.zeros((3, 4, n, 4), dtype=bool)
        raw["decision"][1, 2, 3, 0] = True
        raw["norm"].fill(1.0)
        raw["slots"][..., 2, 0] = 1
        raw["slots"][0, 0, 1, 0, 2] = 0.5
        raw["logits"][:, :, 6, 3] = 1
        raw["logits"][:, :, 20, 1] = 1
        raw["live"][:, :, 1, 3] = 1
        raw["live"][0, 0, 0, 1] = 0.001
        raw["prefix"][1, 0, 0, 3] = 0.002
        raw["wrong"][2, 1, 1] = 1
        raw["control"][2, 0, 3] = 2
        self.pred = np.zeros((3, n, 28), np.int8)
        self.pred[:, :, 6] = 3
        self.pred[:, :, 19] = 2
        self.pred[:, :, 26] = 1
        self.weights = np.zeros((3, 3, 3, 15))
        self.archive = {
            f"s{j}_{arm}_" + k.replace(".", "_"): np.array([j, i])
            for j in range(3)
            for i, arm in enumerate(("full", "external", "direct"))
            for k in _WEIGHTS
        }
        self.replay = Mock(return_value=np.array([0.002, 0.004]))
        self.rule = Mock(return_value=1e-9)
        modules = {
            "rtm_repair_memodayveto_replay": SimpleNamespace(check=self.replay),
            "rtm_repair_memodayveto_rule": SimpleNamespace(check=self.rule),
        }
        self.enterContext(patch.dict(sys.modules, modules))

    def check(self):
        return checks(self.public, self.raw, self.pred, self.archive, self.weights)

    def test_delegation_and_counters(self):
        result = self.check()
        self.assertEqual(result.shape, (3, 13))
        np.testing.assert_allclose(
            result[0, :8], [0.001, 0, 0, 0, 0, 0.002, 0.004, 1e-9]
        )
        np.testing.assert_array_equal(
            result[:, 8:],
            [
                [1, 0, 0, 0, 0],
                [0, 1, 0, 0, 0],
                [0, 0, 0, 1, 1],
            ],
        )
        self.rule.assert_called_once_with(self.raw, self.weights, self.public["gate"])
        self.assertEqual(self.replay.call_count, 3)
        for j, call in enumerate(self.replay.call_args_list):
            slots, previous, states, codes, weights, gate, decisions = call.args
            self.assertIs(slots, self.raw["slots"])
            self.assertIs(gate, self.public["gate"])
            np.testing.assert_array_equal(previous.ravel(), self.public["previous"])
            np.testing.assert_array_equal(decisions, self.raw["decision"][j])
            self.assertTrue(np.shares_memory(codes, self.raw["codes"][j]))
            self.assertTrue(np.shares_memory(states, self.raw["states"][j]))
            for i, params in enumerate(weights):
                self.assertEqual(set(params), set(_WEIGHTS))
                np.testing.assert_array_equal(params["encode.0.weight"], [j, i])

    def test_thresholds_and_restoration(self):
        self.rule.return_value = 2e-8
        with self.assertRaises(AssertionError):
            self.check()
        self.rule.return_value = 0
        for invalid in ([0.0031, 0], [0, 0.0051]):
            self.replay.return_value = np.array(invalid)
            with self.assertRaises(AssertionError):
                self.check()
        self.replay.return_value = np.zeros(2)
        self.raw["restored"][0, 0, 3] = 1e-5
        with self.assertRaisesRegex(AssertionError, "corrected"):
            self.check()

    def test_arm_indices_and_allocation(self):
        for col in (0, 18, 19, 25, 27):
            self.pred[1, 1, col] ^= 1
            with self.assertRaises(AssertionError):
                self.check()
            self.pred[1, 1, col] ^= 1
        self.raw["sample"][0] = 64
        with self.assertRaisesRegex(AssertionError, "Live samples"):
            self.check()
        self.raw["sample"][0] = 0
        self.raw["slots"][0, 1, 3, 2, 4] = 1e-7
        with self.assertRaises(AssertionError):
            self.check()

    def test_invalid_shapes_and_finiteness(self):
        self.raw["norm"][1, 33, 0] = 0
        with self.assertRaises(ValueError):
            self.check()
        self.raw["norm"].fill(1)
        self.raw["wrong"][2, 43, 1] = np.nan
        with self.assertRaises(ValueError):
            self.check()
        self.raw["wrong"].fill(0)
        self.raw["decision"] = self.raw["decision"].astype(int)
        with self.assertRaises(ValueError):
            self.check()


if __name__ == "__main__":
    unittest.main()
