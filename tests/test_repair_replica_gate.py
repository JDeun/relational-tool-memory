"""R6594–98 gate, activation and paired harm checks with synthetic inputs."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_replica_activation as activation
import rtm_repair_replica_gate as gate
import rtm_repair_replica_harm as harm


class ReplicaGateTest(unittest.TestCase):
    def test_ridge_via_augmented_primal_with_unpenalized_intercept(self):
        rng = np.random.default_rng(659401)
        x = rng.normal(size=(288, 8))
        x[:, 0] = 4
        x[:, 7] = x[:, 3]
        x[120:] += 9
        score, coef, center = gate.fit(x)
        mean = np.average(x[:120], axis=0)
        normalized = np.array([(r - mean) / np.linalg.norm(r - mean) for r in x])
        design = np.column_stack((normalized, np.ones(len(x))))
        penalty = np.column_stack((np.sqrt(0.1) * np.eye(8), np.zeros(8)))
        targets = np.repeat([1.0, -1.0, 0.0], [48, 72, 8])
        weights = np.linalg.lstsq(
            np.vstack((design[:120], penalty)), targets, rcond=None
        )[0]
        np.testing.assert_allclose(center, mean, atol=1e-12, rtol=0)
        np.testing.assert_allclose(coef, weights, atol=1e-12, rtol=0)
        np.testing.assert_allclose(score, design[120:] @ weights, atol=1e-12, rtol=0)

    def test_one_held_change_cannot_affect_other_rows_or_parameters(self):
        rng = np.random.default_rng(659402)
        u = {k: rng.normal(size=(288, 7)) for k in ("prefix_middle", "prefix_mlpInput")}
        text = [
            f"{'수리' if i % 2 else 'Task'} {i % 6}{'?' * (i % 5 + 1)}"
            for i in range(288)
        ]
        before = gate.classify(u, text)
        row = 213
        text[row] = "Ω☂§" * 120
        for block in u.values():
            block[row] = 1e6
        after = gate.classify(u, text)
        keep = np.arange(168) != row - 120
        self.assertFalse(
            np.allclose(before["score"][:, ~keep], after["score"][:, ~keep])
        )
        for key, original in before.items():
            if key in ("score", "active"):
                np.testing.assert_allclose(
                    after[key][:, keep], original[:, keep], atol=1e-12, rtol=0
                )
            else:
                np.testing.assert_allclose(after[key], original, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(gate.ngrams(text)[row], 0)
        for option in ("A", "B"):
            text[row] = f"Question\n{option}. Answer"
            with self.assertRaises(ValueError):
                gate.classify(u, text)

    def test_zero_score_enables_write(self):
        score = np.tile([-1e-10, 0, 1e-10], 56)
        u = dict.fromkeys(("prefix_middle", "prefix_mlpInput"), np.zeros((288, 1)))
        with patch.object(gate, "fit", return_value=(score, np.zeros(2), np.zeros(1))):
            result = gate.classify(u, ["abc"] * 288)
        np.testing.assert_array_equal(
            result["active"][:4], np.tile([False, True, True], (4, 56))
        )
        self.assertTrue(result["active"][4].all())
        self.assertFalse(result["active"][5].any())


class ReplicaAcceptanceTest(unittest.TestCase):
    def test_split_cutoffs_and_relative_cost(self):
        use = np.zeros((2, 6, 168), bool)
        counts = [
            (44, 44, 2, 1),
            (43, 44, 2, 1),
            (44, 43, 2, 1),
            (44, 44, 3, 2),
            (48, 48, 48, 24),
            (0, 0, 0, 0),
        ]
        for i, row in enumerate(counts):
            for start, n in zip((0, 48, 96, 144), row, strict=True):
                use[:, i, start : start + n] = True
        auto = np.full((2, 2, 6, 7, 2, 4), 0.7)
        auto[:, :, 0, 2] -= 0.001
        auto[1, 1, 0, 4, 0] -= 0.001001
        auto[:, :, 0, 0] -= 0.02
        with (
            patch.object(activation, "PINS", dict.fromkeys((6594, 6596))),
            patch.object(
                activation.io, "load", side_effect=[{"auto": auto}, {"active": use}]
            ),
        ):
            _, result = activation.report()
        expected = [
            [True, True, True, True],
            [False, True, True, True],
            [True, False, True, True],
            [True, True, False, False],
            [True, True, False, False],
            [False, False, True, True],
        ]
        np.testing.assert_array_equal(result["classPass"], [expected, expected])
        np.testing.assert_array_equal(
            result["paired"][:, 0],
            np.tile((np.arange(48) >= 2) & (np.arange(48) < 44), (2, 1)),
        )
        np.testing.assert_array_equal(np.argwhere(~result["cost"]), [[1, 1, 0, 1, 0]])
        with self.assertRaises(ValueError):
            activation.rates(use.astype(float))

    def test_any_order_changes_but_both_orders_required_for_accuracy(self):
        target = np.array([[0, 1], [1, 0], [1, 0], [0, 1]])
        base = np.array([[0, 1], [1, 1], [1, 0], [1, 0]])
        forced = np.array([[0, 0], [1, 0], [-1, 0], [1, 1]])
        logits = (
            np.array([[0, 1]]) == np.stack([base, base, forced])[..., None]
        ).astype(float)[None]
        use = np.array(
            [[1, 0, 0, 1], [0, 1, 1, 0], [1, 1, 0, 0], [0, 0, 1, 1], [1] * 4, [0] * 4],
            bool,
        )
        result = harm.assess(logits, target, use)[0]
        before = np.array([1, 0, 1, 0], bool)
        after = np.array([0, 1, 0, 0], bool)
        for i, enabled in enumerate(use):
            correct = np.where(enabled, after, before)
            expected = np.column_stack(
                [before, correct, enabled, before & ~correct, ~before & correct]
            )
            np.testing.assert_array_equal(result[i], expected)
        logits[:, 1, 0, 0, 0] += 0.002
        with self.assertRaises(ValueError):
            harm.assess(logits, target, use)

    def test_loss_on_one_seed_or_split_blocks_acceptance(self):
        pairs = np.random.default_rng(659403).permutation(48).reshape(24, 2)
        priority = np.empty(48, int)
        priority[pairs.ravel()] = np.tile([0] * 4 + [1] * 4, 6)
        gold = np.stack((priority, 1 - priority), axis=1)
        display = np.tile([[0, 1], [1, 0]], (12, 1))
        use = np.zeros((2, 6, 168), bool)
        use[:, 4] = True
        use[:, 0, 96] = True
        use[:, 1, 144] = True
        checks = {
            "classPass": np.ones((2, 6, 4), bool),
            "cost": np.ones((2, 2, 6, 2, 2), bool),
        }
        checks["classPass"][0, 2, 1] = False
        checks["cost"][1, 0, 3, 0, 1] = False
        eye = np.eye(2)
        cap = {
            "logits": np.tile(eye, (24, 1)),
            "literal_logits": eye[gold].reshape(-1, 2),
        }
        archives = [{"active": use}, {"pairs": pairs}, checks]
        for m in range(2):
            v = {"display": display}
            for label in ("separate", "product", "productSoft"):
                v[label + "_literal"] = np.tile(eye[gold], (2, 3, 1, 1, 1))
                v[label + "_ordinary_logits"] = np.tile(eye[display], (2, 3, 1, 1, 1))
            v["product_literal"][:, 2] = 0
            if m == 0:
                v["productSoft_literal"][1, 2, 0, 1] = 0
            else:
                v["productSoft_ordinary_logits"][0, 2, 0, 0] = 0
            archives.extend([v, cap])
        with (
            patch.object(harm, "PINS", dict.fromkeys(range(6588, 6598))),
            patch.object(harm.io, "load", side_effect=archives),
        ):
            _, result = harm.report()
        np.testing.assert_array_equal(result["literalGold"], gold)
        np.testing.assert_array_equal(
            result["noLoss"],
            [
                [False, True, True, True, False, True],
                [True, False, True, True, False, True],
            ],
        )
        np.testing.assert_array_equal(
            result["pass"],
            [
                [False, True, False, True, False, True],
                [True, False, True, False, False, True],
            ],
        )
