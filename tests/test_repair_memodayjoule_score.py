"""Ensure incorrect responses, extra rereads, and mixed block outcomes veto savings."""

import unittest

import numpy as np
from rtm_repair_memodayjoule_policy import compare
from rtm_repair_memodayjoule_score import decision
from rtm_repair_memodayjoule_verify import audit, validate


class EnergyDecision(unittest.TestCase):
    def test_controls_and_day_order(self):
        rng = np.random.default_rng(861101)
        ref = {
            "prediction": rng.integers(8, size=(2, 1, 26, 256, 32)),
            "mask": rng.random((2, 1, 26, 256)) < 0.5,
        }
        order = np.random.default_rng(858404).permutation(np.arange(256) % 32)
        for j in range(2):
            arms = (0, 10, 22, 17 if j else 24)
            pred = np.stack(
                [
                    ref["prediction"][j, 0, a, np.arange(256), order].reshape(32, 8)
                    for a in arms
                ],
                axis=1,
            )
            mask = np.stack([ref["mask"][j, 0, a].reshape(32, 8) for a in arms], axis=1)
            raw = {
                "timedOrder": order.reshape(32, 8),
                "timedPred": pred,
                "timedMask": mask,
            }
            self.assertFalse(compare(raw, ref, j).any())
            mask[2, 2, 1] ^= True
            pred[5, 3, 2] ^= 1
            found = compare(raw, ref, j)
            np.testing.assert_array_equal(found, [[0, 0, 0, 1], [0, 0, 1, 0]])
            np.testing.assert_array_equal(found, validate(raw, ref, j))

    def test_all_four_blocks_and_accuracy(self):
        def evaluate(expected):
            row["hits"] = row["blockHits"].sum(0)
            row["joules"] = row["blockJ"].sum(0)
            row["joulesPerCorrect"] = row["joules"] / row["hits"]
            s = decision(row)
            np.testing.assert_array_equal(s["eligible"], expected)
            for k, x in audit(row).items():
                np.testing.assert_allclose(x, s[k], atol=1e-11)

        row = {
            "blockJ": np.tile([9.0, 12.0, 12.0, 12.0], (4, 1)),
            "blockHits": np.full((4, 4), 32),
            "valid": np.ones(4, bool),
            "wallSum": np.array([95.0, 100.0, 100.0, 99.0]),
        }
        evaluate([True, True, False])
        row["blockJ"][0, 1] = 9.0
        row["blockHits"][2, 2] = 33
        evaluate([False, False, False])
        row["blockJ"][0, 1] = 12.0
        row["valid"][1] = False
        row["wallSum"][3] = 120.0
        evaluate([False, False, True])
        row["blockHits"][0, 3] = 0
        evaluate([False, False, False])
