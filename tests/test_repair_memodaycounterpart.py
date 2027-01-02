"""Synthetic squares for selected-report reuse and the independent replay."""

import unittest

import numpy as np
import rtm_repair_memodaycounterpart_data as m
from rtm_repair_memodaycounterpart_score import grade
from rtm_repair_memodaycounterpart_verify import check

eq = np.testing.assert_array_equal


def fixture(changing=16, same_contexts=16):
    # Reports 0 and 2 repeat within one institution. The other two switch.
    index = np.tile([[0, 1], [0, 2], [3, 2], [1, 3]], (64, 1, 1))
    index[4 * same_contexts :] = [[0, 1], [1, 3], [3, 2], [2, 0]]
    signs = np.tile(np.repeat([1, -1], 4), 8)
    signs = np.tile(np.stack((signs, -signs)), (3, 1, 1))
    left = np.arange(256).reshape(2, 64, 2)
    right = np.empty((3, 2, 64, 2, 2), int)
    right[..., 0] = left
    right[..., 1] = signs[..., None] == [-1, 1]
    bank = {"index": index, "left": left, "right": right}
    a, b = m.focus.labels(index).transpose(2, 0, 1)
    truth = np.where(signs[0, ..., None] > 0, a, b)
    scores = np.broadcast_to(2.0 * truth - 1, (3, 10, 2, 64, 4)).copy()
    scores[:, 1] = 0
    # The shared reader is wrong exactly when the queried fact changes.
    scores[0, 0, :, : 4 * changing] *= np.where(a != b, -1, 1)[: 4 * changing]
    return bank, {"direction": signs, "scores": scores, "pred": scores > 0}


class CounterpartTest(unittest.TestCase):
    def test_groups_edges_and_tracks_institution_across_both_questions(self):
        data = m.pair(*fixture())
        eq(data["edge"][0], [[0, 1], [0, 3], [1, 2], [2, 3]])
        eq(data["tenant"][0], [[0, 0], [1, 0], [1, 1], [0, 1]])
        eq(data["tenant"][4], 1 - data["tenant"][0])
        eq(data["other"][0], [[1, 2], [0, 3], [0, 3], [2, 1]])
        eq(data["truth"][:2], [[1, 1, 0, 0]] * 2)
        eq(data["truth"][2:4], [[1, 0, 1, 0]] * 2)
        eq(data["conflict"][0, 0], [False, True])
        eq(data["conflict"][2, 0], [True, False])
        eq(data["scores"][0, 0, 0], [1, -1])

    def test_aggregate_tie_cannot_hide_decision_flips(self):
        bank, policy = fixture()
        data = m.pair(bank, policy)
        result = grade(data)
        eq(result["n"], [256, 128])
        eq(result["flips"][0], [256, 0, 0, 0, 0, 0])
        eq(result["minimum"], result["flips"])
        eq(result["hits"][:, 0], [[0, 256], [0, 128]])
        eq(result["hits"][0, 2], [256, 256])
        eq(result["gain"][:, 0], [[128, 128], [64, 64]])
        eq(result["loss"], result["gain"])
        eq(result["maxDiff"][:, 0], 2)
        eq(result["medianDiff"][:, 0], 2)
        eq(result["candidate"][0], [False, True, True, True, True, True])
        eq(result["rateDiff"], [1, 1])
        eq(result["ci"], np.ones((2, 2)))
        self.assertTrue(check(bank, policy, data, result)["reproduced"])

    def test_earlier_edge_is_the_source_of_forward_reuse(self):
        bank, policy = fixture(changing=0)
        # Report 1 in the first slot belongs to tenant 1 then tenant 0.
        policy["scores"][0, 0, 1, 0, 0] *= -1
        policy["pred"] = policy["scores"] > 0
        data = m.pair(bank, policy)
        result = grade(data)
        eq(result["loss"][0, 0], [1, 0])
        eq(result["gain"][0, 0], [0, 1])
        eq(result["flips"][:, 0], [1, 0])
        eq(result["candidate"][:, 0], [False, True])
        check(bank, policy, data, result)

    def test_score_tolerance_is_inclusive_and_zero_is_a_negative_decision(self):
        for value, flips, eligible in (
            (-1e-4, 0, True),
            (-1.01e-4, 0, False),
            (1e-9, 1, False),
        ):
            bank, policy = fixture()
            policy["scores"][0, 8] = 0
            policy["scores"][0, 8, 0, 0, 0] = value
            policy["pred"] = policy["scores"] > 0
            result = grade(m.pair(bank, policy))
            eq(result["flips"][:, 4], flips)
            eq(result["candidate"][:, 4], eligible)
            eq(result["medianDiff"][:, 4], 0)

    def test_context_draws_reweight_the_same_institution_subset(self):
        bank, policy = fixture(changing=3, same_contexts=8)
        data = m.pair(bank, policy)
        result = grade(data)
        eq(result["rateDiff"], [3 / 16, 3 / 8])
        draw = np.random.default_rng(930401).integers(16, size=(4096, 16))
        changed = (draw < 3).sum(1)
        kept = (draw < 8).sum(1)
        valid = kept > 0
        eq(result["validDraws"], [4096, valid.sum()])
        eq(result["ci"][0], np.quantile(changed / 16, [0.025, 0.975]))
        eq(result["ci"][1], np.quantile(changed[valid] / kept[valid], [0.025, 0.975]))
        check(bank, policy, data, result)

    def test_empty_subset_is_not_a_successful_reuse(self):
        bank, policy = fixture(same_contexts=0)
        data = m.pair(bank, policy)
        result = grade(data)
        eq(result["n"], [256, 0])
        eq(result["validDraws"], [4096, 0])
        eq(result["candidate"][1], False)
        check(bank, policy, data, result)

    def test_reject_malformed_pair_or_unreliable_decisions(self):
        for key in ("index", "direction", "pred", "scores"):
            bank, policy = fixture()
            if key == "index":
                bank["index"][:4, 0] = [0, 3]
            elif key == "direction":
                policy[key][0, 1] *= -1
            elif key == "pred":
                policy[key][0, 6, 0, 0, 0] ^= True
            else:
                policy[key][0, 7, 1, 0, 0] = np.nan
            with self.assertRaises(ValueError):
                m.pair(bank, policy)

    def test_independent_join_and_result_comparisons_reject_tampering(self):
        bank, policy = fixture()
        data = m.pair(bank, policy)
        result = grade(data)
        wrong = data["other"].copy()
        wrong[0, 0, 1] ^= 1
        with self.assertRaises(AssertionError):
            check(bank, policy, data | {"other": wrong}, result)
        with self.assertRaises(AssertionError):
            check(bank, policy, data, result | {"gain": result["gain"] + 1})
        bank["right"][0, 1, 1, :, 1] ^= 1
        with self.assertRaises(AssertionError):
            check(bank, policy, data, result)
