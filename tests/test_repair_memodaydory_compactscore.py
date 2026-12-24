"""Synthetic timing and memory gates for prefix reuse. No captured prompts."""

import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_compactcheck import check
    from rtm_repair_memodaydory_compactrun import common, schedule
    from rtm_repair_memodaydory_compactscore import summary


@unittest.skipIf(torch is None, "requires torch")
class Timing(unittest.TestCase):
    def setUp(self):
        tok = torch.tensor([[5, 1, 2, 1, 9], [5, 1, 7, 1, 9]] * 4).repeat(8, 1, 1)
        loc = torch.tensor([[4, 1, 2], [4, 2, 1]] * 4).repeat(8, 1, 1)
        lengths, shared = common(tok, loc)
        shape = (2, 4, 8)
        data = {
            "lengths": lengths,
            "shared": shared,
            "width": np.array(5),
            "ids": tok.numpy(),
            "order": schedule(),
            "scores": np.ones((*shape, 4, 2), np.float32),
            "ns": np.full(shape, 1000, np.int64),
            "peak": np.full(shape, 1100, np.int64),
            "baseline": np.full(shape, 100, np.int64),
            "counts": np.full((*shape, 4), 40, np.int64),
        }
        data["counts"][1, :, :, 3] = 32
        data["peak"][1] = 1000
        data["ns"][1] = 900
        self.raw = data
        self.prior = {"lengths": lengths, "scores": np.ones((7, 8, 4, 2), np.float32)}

    def replay(self):
        report = summary(self.raw, self.prior)
        audit = check(self.raw, self.prior, report)
        self.assertTrue(audit["reproduced"])
        return report

    def test_regression_gates(self):
        np.testing.assert_array_equal(self.replay()["kept"], True)
        self.raw["ns"][1, 0, 0] += 1
        self.raw["peak"][1, 1, 0] += 1
        self.raw["scores"][1, 2, 0, 0, 0] += 0.003
        self.prior["scores"][3, 0, 0, 0] = -1
        r = self.replay()
        np.testing.assert_array_equal(r["kept"], False)
        np.testing.assert_array_equal(r["same"], [True, True, False, False])

    def test_sign_change_near_zero(self):
        self.prior["scores"][0, 0, 0, 0] = 0
        self.raw["scores"][:, 0, 0, 0, 0] = [0.0, 1e-6]
        r = self.replay()
        self.assertLess(r["maxError"][1, 0], 0.002)
        self.assertFalse(r["same"][0])

    def test_position_count_and_forgery(self):
        self.raw["counts"][1, 1, 0, 3] += 1
        with self.assertRaises(AssertionError):
            self.replay()
        self.raw["counts"][1, 1, 0, 3] -= 1
        result = summary(self.raw, self.prior)
        result["extraSavedPct"][0] += 1
        with self.assertRaises(AssertionError):
            check(self.raw, self.prior, result)

    def test_token_disagreement(self):
        self.raw["ids"][0, 1, 0] += 1
        with self.assertRaises(AssertionError):
            self.replay()
