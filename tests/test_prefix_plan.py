"""R5873/74. Synthetic display alignment, frozen calibration and paired decisions."""

import unittest

import numpy as np
import rtm_prefix_plan as plan
import rtm_prefix_score as score


def _inputs(seed):
    rng = np.random.default_rng(seed)
    sign = np.tile([1, 1, -1, -1], 28)
    order = plan.data.old.orders()[1]
    table_order = plan.data.orders()[2]

    def logits(display):
        gap = rng.integers(-16, 17, size=(112, 2)) / 8
        gap += sign[:, None] * [0.75, -0.75]
        offset = rng.normal(size=224)
        return np.column_stack((gap.ravel()[display] + offset, offset))

    return {"logits": logits(table_order)}, {
        "logits": np.stack([logits(order) for _ in range(3)]),
        "lengths": np.arange(224) + 5,
    }


def _events(mask):
    y = np.tile([1, 1, 0, 0], 12)
    truth = np.array([[y, 1 - y], [1 - y, y]], dtype=np.uint8)
    requested = mask.reshape(-1, 2, 48)[:, :, None, :]
    reply = np.where(requested, np.arange(2)[:, None], 2).astype(np.uint8)
    return {"truth": truth, "reply": reply}


def _stack(rows):
    return {k: np.stack([row[k] for row in rows]) for k in rows[0]}


class PrefixPlan(unittest.TestCase):
    def test_display_alignment_development_only_and_opposite_directions(self):
        table, attention = _inputs(56)
        results = plan.estimate(table, attention)
        direct = plan.data.old.orders()[1]
        other = plan.data.orders()[2]
        self.assertEqual(results["prob"].shape, (37, 2, 48))
        np.testing.assert_array_equal(results["prob"][:, 1], 1 - results["prob"][:, 0])
        np.testing.assert_array_equal(results["prob"][4], 0.5)
        for i, x in enumerate((*attention["logits"], table["logits"])):
            display = direct if i < 3 else other
            sorted_pair = x[np.argsort(display)].reshape(112, 2, 2)
            diff = sorted_pair[:, :, 0] - sorted_pair[:, :, 1]
            margin = (diff[:, 0] - diff[:, 1]) / 2
            np.testing.assert_allclose(results["score"][i], margin, atol=1e-13)
            grid = np.array([0, 0.25, 0.5, 1, 2, 4, 8])
            prob = (1 + np.tanh(grid[:, None] * margin / 2)) / 2
            loss = ((prob[:, :64] - np.tile([1, 1, 0, 0], 16)) ** 2).mean(1)
            np.testing.assert_allclose(results["cv"][i], loss, atol=1e-13)
            np.testing.assert_allclose(
                results["prob"][i, 0], prob[loss.argmin(), 64:], atol=1e-13
            )

        attention["logits"][:, direct >= 128, 0] += 19
        table["logits"][other >= 128, 0] += np.arange(96)
        changed = plan.estimate(table, attention)
        for key in ("cv", "scale", "single_bias", "single_index"):
            np.testing.assert_array_equal(results[key], changed[key])
        self.assertGreater(abs(results["prob"] - changed["prob"]).max(), 0.1)

    def test_single_display_selection_and_check_budget(self):
        table, attention = _inputs(57)
        result = plan.estimate(table, attention)
        first = np.random.default_rng(586301).integers(2, size=(16, 112))
        choice = np.vstack((first, 1 - first))
        idx = np.argsort(plan.data.old.orders()[1])[2 * np.arange(112) + choice]
        np.testing.assert_array_equal(result["single_index"], idx)
        np.testing.assert_array_equal(
            result["single_tokens"], attention["lengths"][idx]
        )
        gap = attention["logits"][1, idx, 0] - attention["logits"][1, idx, 1]
        for i in range(112):
            keep = np.arange(64) // 4 != i // 4
            expected = (gap[:, i] - gap[:, :64][:, keep].mean(1)) * (
                1 - 2 * choice[:, i]
            )
            np.testing.assert_allclose(result["score"][5:, i], expected, atol=1e-12)
        own, common = result["mask"]
        np.testing.assert_array_equal(own[:, 0], own[:, 1])
        self.assertTrue((own.sum(-1) <= 12).all())
        self.assertEqual(own.sum(-1).max(), 12)
        self.assertFalse(own[4].any())
        ranks = np.random.default_rng(586303).permutation(48)
        np.testing.assert_array_equal(common, np.broadcast_to(ranks < 12, common.shape))
        for i, p in enumerate(result["prob"][:, 0]):
            gains = np.round(0.25 * 0.75 * (2 * np.maximum(p, 1 - p) - 1) ** 2, 14)
            ties = np.random.default_rng(585301).permutation(48)
            ordered = sorted(range(48), key=lambda j: (-gains[j], ties[j]))
            wanted = sorted(j for j in ordered[:12] if gains[j] > 0.04)
            np.testing.assert_array_equal(np.flatnonzero(own[i, 0]), wanted)

    def test_aggregate_both_models_and_price_conditional_replies(self):
        v = _stack([plan.estimate(*_inputs(seed)) for seed in (59, 60)])
        events = _events(v["mask"])
        result = score.aggregate(v, events)
        prob = v["prob"][:, None]
        mask = v["mask"]
        prior = 0.75 * prob + 0.25 * (1 - prob)
        pre_loss = (
            0.75 * (prior - events["truth"][:, 0]) ** 2
            + 0.25 * (prior - events["truth"][:, 1]) ** 2
        ).mean(axis=(-1, -2))
        np.testing.assert_allclose(
            result["preRisk"], np.repeat(pre_loss, 2, axis=1), atol=1e-13
        )
        per_branch = []
        for flip in range(2):
            target = events["truth"][:, flip]
            forecast = np.where(mask, (1 - prob if flip else prob), prior)
            per_branch.append((forecast - target) ** 2 + 0.04 * mask)
        np.testing.assert_allclose(
            result["itemCost"], np.stack(per_branch, axis=-2), atol=1e-13
        )
        expected = (0.75 * per_branch[0] + 0.25 * per_branch[1]).mean(-2)
        tool = expected.reshape(2, 2, 37, 12, 4).mean(-1)
        combined = np.concatenate(
            [tool[:, :, :5], tool[:, :, 5:].mean(axis=2, keepdims=True)], axis=2
        )
        np.testing.assert_allclose(result["tool"], combined, atol=1e-13)
        np.testing.assert_allclose(result["mean"], combined.mean(-1), atol=1e-13)
        diff = combined - combined[:, :, :1]
        np.testing.assert_allclose(result["delta"], diff.mean(-1), atol=1e-13)
        np.testing.assert_allclose(
            result["se"], diff.std(-1, ddof=1) / np.sqrt(12), atol=1e-13
        )
        np.testing.assert_allclose(result["mean"][:, 0, 4], 0.25)
        np.testing.assert_allclose(result["mean"][:, 1, 4], 0.26)
        np.testing.assert_array_equal(result["count"][:, 1], 12)
        events["reply"][events["reply"] == 2] = 0
        with self.assertRaises(ValueError):
            score.aggregate(v, events)

    def test_adopt_on_mean_of_single_draw_losses_not_mean_probability(self):
        # These single draws average to the RTM forecast, but have extra variance.
        # None reaches the mapping check price at the registered flip probability.
        y = np.tile([1, 1, 0, 0], 12)
        aligned = np.full((2, 37, 48), 0.5)
        aligned[:, 0] = 0.56
        aligned[:, 5:21] = 0.40
        aligned[:, 21:] = 0.72
        aligned[1, 1] = aligned[1, 0]
        positive = np.where(y, aligned, 1 - aligned)
        prob = np.stack([positive, 1 - positive], axis=2)
        mask = np.zeros((2, 2, 37, 2, 48), dtype=bool)
        mask[:, 1] = np.random.default_rng(586303).permutation(48) < 12
        result = score.aggregate({"prob": prob, "mask": mask}, _events(mask))
        np.testing.assert_allclose(result["delta"][:, 0, 5], 0.25 * 0.16**2)
        np.testing.assert_array_equal(result["pass"][:, 0, 5], True)
        np.testing.assert_array_equal(result["adopt"], [True, False])
        # A gain supported by one tool only fails the paired uncertainty gate.
        prob[1, 1, :, :4] = np.where(_events(mask)["truth"][:, 0, :4], 0.28, 0.72)
        result = score.aggregate({"prob": prob, "mask": mask}, _events(mask))
        self.assertGreater(result["delta"][1, 0, 1], 0.005)
        self.assertFalse(result["pass"][1, 0, 1])
        self.assertFalse(result["adopt"][1])
