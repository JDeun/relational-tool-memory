"""Fabricated three-stage transfers only."""

import unittest
from unittest.mock import patch

from rtm_hop_audit import audit, independent


def fixture():
    first, second, third = "Choose bay", "Beryl Bay dock", "Permit for Yonder"
    record = {
        "question": "What permit?",
        "answer": "Blue",
        "sub_task": {third: "Blue", first: "BERYL BAY", second: "Yonder"},
        "tools": {
            second: {"name": "harbor"},
            third: {"name": "ticket"},
            first: {"name": "beach"},
        },
    }
    parent = {
        "question": "WHAT permit",
        "answer": "blue",
        "question_decomposition": [
            {"question": first, "answer": "beryl-bay"},
            {"question": second, "answer": "yonder"},
            {
                "question": "summary",
                "answer": "Blue",
                "details": [{"question": third, "answer": "blue"}],
            },
        ],
    }
    return record, parent


class ReferenceAudit(unittest.TestCase):
    def test_identity_and_order(self):
        r, m = fixture()
        self.assertEqual(
            independent([r], [m]),
            {
                "What permit?": (
                    ("Choose bay", "Beryl Bay dock"),
                    ("Beryl Bay dock", "Permit for Yonder"),
                )
            },
        )
        self.assertEqual(
            audit([r], [m], 1), {"eligible": 1, "edges": 2, "passed": True}
        )
        r["sub_task"] = dict(reversed(r["sub_task"].items()))
        last = m["question_decomposition"][-1]["details"][0]
        m["question_decomposition"][-1] = {**last, "details": []}
        self.assertTrue(audit([r], [m], 1)["passed"])

    def test_ambiguity_names_and_leakage(self):
        r, m = fixture()
        self.assertFalse(independent([r, r], [m]))
        self.assertFalse(independent([r], [m, m]))
        r["tools"]["Choose bay"]["name"] = "Harbor"
        self.assertFalse(independent([r], [m]))
        r, m = fixture()
        r["tools"]["Choose bay"]["description"] = "Potential Beryl Bay"
        self.assertFalse(independent([r], [m]))
        r["tools"]["Choose bay"]["description"] = "Potential Beryl Bays"
        self.assertTrue(independent([r], [m]))
        m["question_decomposition"][-1]["details"][0]["answer"] = "red"
        self.assertFalse(independent([r], [m]))

    def test_same_count_wrong_direction_is_rejected(self):
        r, m = fixture()
        with (
            patch("rtm_hop_source.path", return_value=[(0, 2), (2, 1)]),
            self.assertRaises(ValueError),
        ):
            audit([r], [m], 1)
