"""Synthetic checks of frozen account routing across reversed event orders."""

import unittest

import numpy as np
from rtm_repair_memotwocross_route import diagnostics, routes


def fixture():
    parts = []
    for i in range(192):
        a, b, ref = "계정 K17에서 변경", "M42의 수정", f"reference {i}"
        parts.extend(
            (
                [a, b, ref, "read the file"],
                [b, a, ref, "open the record"],
                [a, b, ref, "cancel the request"],
                [b, a, ref, "translate this"],
            )
        )
    scores = np.ones((2, 888, 7, 2))
    scores[:, :768, 0, 0] = -1
    scores[0, :768, 1, 0] = np.tile([1, 3, 6, -1], 192)
    scores[1, :768, 1, 0] = np.tile([2, 2, 2, 2], 192)
    scores[:, 2, :2, 1] = 0
    scores[:, 3, :2, 1] = -0.5
    raw = np.full((2, 888, 7), -1, dtype=np.int8)
    raw[:, :768, 0] = np.tile([1, 0, 1, 0], 192)
    raw[0, :768, 1] = np.tile([0, 1, 0, 0], 192)
    raw[1, :768, 1] = np.tile([0, 1, 0, 1], 192)
    raw[:, 2:4, :2] = -1
    return {"test": np.asarray(parts)}, {"scores": scores, "route": raw}


class CrossRoute(unittest.TestCase):
    def test_first_prefix_and_reverse_are_independent_of_action(self):
        public, sealed = fixture()
        result = routes(public, sealed)
        self.assertEqual(result.dtype, np.int8)
        np.testing.assert_array_equal(result[..., :2], sealed["route"][..., :2])
        np.testing.assert_array_equal(result[:, 768:], -1)
        # The second model has a tie in both orders, so favors the first event.
        np.testing.assert_array_equal(result[1, :8, 2], [0, 1, -1, -1, 0, 1, 0, 1])
        # The first model sees the same M42 decision in both orders even when
        # a duplicate action has a different contextual score.
        np.testing.assert_array_equal(result[0, :8, 2], [1, 1, -1, -1, 1, 1, 1, 1])
        audit = diagnostics(public, sealed)
        np.testing.assert_array_equal(
            audit["representative"][:8], [0, 1, 0, 1, 4, 5, 4, 5]
        )
        np.testing.assert_array_equal(audit["mirror"][:8], [1, 0, 1, 0, 5, 4, 5, 4])
        np.testing.assert_array_equal(audit["spread"][0], np.tile([5, 4], 192))
        np.testing.assert_array_equal(audit["spread"][1], 0)

    def test_match_by_reference_after_row_permutation(self):
        public, sealed = fixture()
        rng = np.random.default_rng(272)
        perm = rng.permutation(768)
        public["test"] = public["test"][perm]
        for key in ("route", "scores"):
            sealed[key][:, :768] = sealed[key][:, perm]
        meta = diagnostics(public, sealed)
        renewed = meta["mirror"]
        np.testing.assert_array_equal(
            public["test"][renewed, :3], public["test"][:, [1, 0, 2]]
        )
        np.testing.assert_array_equal(renewed[renewed], meta["representative"])
        self.assertTrue((meta["representative"] <= np.arange(768)).all())

    def test_reject_distinct_permissions_even_when_sign_agrees(self):
        public, sealed = fixture()
        for row in (1, 800):
            sealed["scores"][0, row, 1, 1] = 2
            with self.assertRaises(ValueError):
                routes(public, sealed)
            sealed["scores"][0, row, 1, 1] = 1

    def test_invalid_ids_or_absent_reversal(self):
        public, sealed = fixture()
        for text in ("M42", "K17 K17", "K17 M42", "K170"):
            changed = public["test"].copy()
            changed[0, 0] = text
            with self.assertRaises(ValueError):
                routes({"test": changed}, sealed)
        public["test"][[1, 3], 2] = "unrelated"
        with self.assertRaises(ValueError):
            routes(public, sealed)

    def test_ordinary_access_and_corrupted_history_forbidden(self):
        public, sealed = fixture()
        for row in (2, 768):
            sealed["route"][1, row, 0] = 1
            with self.assertRaises(ValueError):
                routes(public, sealed)
            sealed["route"][1, row, 0] = -1
