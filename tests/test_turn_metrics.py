"""Synthetic trajectories exercising state accuracy and revision denominators."""

import json
import unittest
from copy import deepcopy

from turn_data import Field, Public
from turn_metrics import score, vocab


def _dialogue(n):
    fields = (
        Field("stone", "", True, ("Pearl", "DontCare")),
        Field("shade", "", False, ()),
    )
    return Public("Demo", fields, (("USER", "Ruby"),) * (n - 1) + (("USER", "Lilac"),))


def _gold(*values):
    return tuple(frozenset(v.split()) for v in values)


def _run(*states):
    base = [
        [[v, "write", "user"] if v else [0, "keep", "none"] for v in state]
        for state in states
    ]
    return {k: deepcopy(base) for k in ("base", "fault", "undo", "snapshot")} | {
        "event": None
    }


class TurnMetricTest(unittest.TestCase):
    def test_vocab(self):
        self.assertEqual(
            vocab(_dialogue(3)), ["", "dontcare", "ruby", "pearl", "lilac"]
        )

    def test_scoring_skips_missing_frames_and_tracks_transitions(self):
        labels = [
            _gold("", ""),
            _gold("ruby", ""),
            None,
            _gold("ruby pink", ""),
            _gold("pearl", "dontcare"),
            _gold("", ""),
        ]
        inside = _run((0, 0), (2, 0), (0, 0), (3, 0), (3, 3), (0, 0))
        external = _run((2, 0), (0, 0), (2, 3), (2, 0), (3, 1), (0, 0))
        metrics = score(
            [(_dialogue(6), labels)], [{"inside": inside, "external": external}]
        )
        m = metrics["inside"]
        self.assertEqual((m["turns"], m["frames"], m["calls"]), (6, 5, 12))
        self.assertEqual(
            (m["active_frames"], m["joint"], m["active"], m["correct"]), (3, 1, 4, 2)
        )
        self.assertEqual(
            (m["empty_frames"], m["empty_joint"], m["wrong"], m["missed"]), (2, 2, 2, 0)
        )
        self.assertEqual(
            (m["add"], m["keep"], m["replace"], m["remove"], m["empty"]),
            (2, 1, 1, 2, 4),
        )
        self.assertEqual(
            (
                m["add_correct"],
                m["keep_correct"],
                m["replace_correct"],
                m["remove_correct"],
            ),
            (1, 0, 1, 2),
        )
        self.assertEqual((m["existing_correct"], m["existing_lost"]), (1, 1))
        self.assertEqual((m["op_write"], m["source_none"], m["injected"]), (4, 8, 0))
        self.assertEqual(m["changed_states"], 0)
        x = metrics["external"]
        self.assertEqual(
            (x["false_positive"], x["empty_joint"], x["missed"]), (1, 1, 1)
        )
        self.assertEqual(
            (x["changed_states"], x["changed_fields"], x["won"], x["lost"]),
            (4, 4, 2, 2),
        )
        self.assertEqual(
            (x["joint_won"], x["joint_lost"], x["active_won"], x["active_lost"]),
            (2, 1, 2, 1),
        )
        self.assertTrue(
            all(type(v) is int for row in metrics.values() for v in row.values())
        )
        self.assertNotIn("ruby", json.dumps(metrics))

    def test_undo_recovery_excludes_baseline_mistakes_and_edit_turn(self):
        labels = [
            _gold("ruby", ""),
            None,
            _gold("ruby", "pearl"),
            _gold("pearl", "ruby"),
        ]
        run = _run((2, 0), (2, 3), (2, 3), (2, 2))
        run["event"] = [0, 0, 3]
        run["fault"] = _run((3, 0), (3, 0), (3, 0), (3, 2))["base"]
        for path in ("undo", "fault"):
            run[path][0][0] = [3, "fault", "fault"]
        run["undo"][1][0] = [2, "keep", "user"]
        run["snapshot"] = _run((2, 0), (2, 0), (2, 0), (2, 2))["base"]
        m = score([(_dialogue(4), labels)], [{"inside": run}])["inside"]
        self.assertEqual(
            (m["injected"], m["injected_scored"], m["injected_lost"]), (1, 1, 1)
        )
        self.assertEqual(
            (m["propagated"], m["next_changed"], m["restored"], m["undo_exact"]),
            (1, 1, 1, 1),
        )
        self.assertEqual(
            (m["post_turns"], m["post_frames"], m["post_active"], m["post_correct"]),
            (3, 2, 4, 3),
        )
        self.assertEqual(
            (m["fault_changed"], m["undo_changed"], m["undo_record_changed"]), (3, 0, 1)
        )
        self.assertEqual(
            (m["fault_correct"], m["fault_lost"], m["fault_gained"]), (2, 2, 1)
        )
        self.assertEqual(
            (m["undo_correct"], m["undo_recovered"], m["snapshot_lost"]), (3, 2, 1)
        )
        self.assertEqual(
            (m["snapshot_changed"], m["snapshot_joint"], m["post_joint"]), (2, 0, 1)
        )

    def test_no_propagation_is_not_a_restoration(self):
        run = _run((2, 0), (3, 0), (3, 0))
        run["event"] = [0, 0, 3]
        for path in ("undo", "fault"):
            run[path][0][0] = [3, "fault", "fault"]
        m = score([(_dialogue(3), [None] * 3)], [{"inside": run}])["inside"]
        self.assertEqual(
            (
                m["injected"],
                m["injected_scored"],
                m["propagated"],
                m["undo_exact"],
                m["restored"],
            ),
            (1, 0, 0, 1, 0),
        )

    def test_reject_invalid_ids_and_truncated_branches(self):
        data = [(_dialogue(1), [None])]
        run = _run((0, 0))
        run["base"][0][0][0] = -1
        with self.assertRaises(ValueError):
            score(data, [{"inside": run}])
        run = _run((0, 0))
        run["fault"] = []
        with self.assertRaises(ValueError):
            score(data, [{"inside": run}])
