"""Check fresh relevance order, score composition, and target access guards."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_trust_panel_trial as trial

seal = trial.seal
forecast = seal.forecast


class RelevanceTrial(unittest.TestCase):
    def test_orders(self):
        blocks, shuffled = forecast.blocks(), forecast.shuffled()
        for orders in (blocks, shuffled):
            self.assertEqual(orders.shape, (32, 256))
            for row in orders:
                np.testing.assert_array_equal(np.sort(row), np.arange(256))
        np.testing.assert_array_equal(shuffled[::2], shuffled[1::2, ::-1])
        np.testing.assert_array_equal(blocks[::2], np.roll(blocks[1::2], 128, axis=1))
        self.assertTrue((blocks[::2, :128] < 128).all())
        self.assertTrue((blocks[::2, 128:] >= 128).all())
        self.assertEqual(
            len(
                {
                    tuple(x)
                    for x in np.vstack(
                        [
                            blocks,
                            shuffled,
                            forecast.carry.orders(),
                            forecast.old.shuffled(),
                        ]
                    )
                }
            ),
            128,
        )

    def test_merge_rejects_changes(self):
        def part(k, p):
            return (
                {k: 0},
                {k: 1},
                {"reset": {"weights": [p], "outputs": {k: [0.25]}}},
                {"block_learn": {"avg": [p], "hashes": {k: "x"}}},
            )

        left = part("off", 0.5)
        right = part("olmo-1b", 0.5)
        merged = seal.merge(left, right)
        self.assertEqual(len(merged[2]["rows"]["reset"]["outputs"]), 2)
        self.assertEqual(len(merged[3]["block_learn"]["hashes"]), 2)
        with self.assertRaises(AssertionError):
            seal.merge(left, part("olmo-1b", 0.51))
        with self.assertRaises(AssertionError):
            seal.merge(left, left)

    def test_half_requires_real_benefit_and_damage(self):
        r = {
            "direct": {
                "block_learn_off": 0.375,
                "random_learn_off": 0.625,
                "partial_off": 0.25,
                "random_all_off": 0.75,
                "reset_off": 0.5,
            },
            "rows": {k + "_learn": {"models": {}} for k in ("block", "random")},
        }

        def check():
            return {
                k: v["off"]["pass"]
                for k, v in trial.diagnostics({"shifted": r}).items()
            }

        self.assertEqual(check(), {"block": True, "random": True})
        r["direct"].update(partial_off=0.5, random_all_off=0.5)
        self.assertEqual(check(), {"block": False, "random": False})

    def test_no_issue_on_wrong_digest_or_unpublished_inputs(self):
        with (
            patch.object(
                seal, "load", return_value=([{"version": 1275}], None, "right")
            ),
            patch.object(
                trial, "publication", side_effect=AssertionError("unpublished")
            ) as head,
            patch.object(trial.provider, "outcomes_for") as issue,
        ):
            with self.assertRaises(AssertionError):
                trial.acquire("wrong")
            head.assert_not_called()
            with self.assertRaisesRegex(AssertionError, "unpublished"):
                trial.acquire("right")
            issue.assert_not_called()

    def test_proof_scope(self):
        paths = seal.paths()
        self.assertEqual(len(paths), len({p.name for p in paths}))
        self.assertIn(forecast.DIRECT.resolve(), paths)
        self.assertIn(seal.trial.HELD.resolve(), paths)
        for v in seal.trial.VERSIONS:
            self.assertNotIn(seal.target(v).resolve(), paths)
        with self.assertRaises(AssertionError):
            seal.verify("olmo-1b", {"run": 1044}, None)
