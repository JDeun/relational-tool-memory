"""Hand-built paired panels for the full tangent comparison grid."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_tangent_cross_grade import summarize


def panel():
    truth = np.array([[1, 0], [1, 1], [0, 1], [0, 0]], dtype=bool)
    allowed = np.ones_like(truth)
    allowed[3] = False
    bits = np.broadcast_to(truth, (5, 5, 4, 2)).copy()
    exits = np.full(bits.shape, 51, dtype=np.int8)
    # Include an ineligible error at 46 and one locked 42 exit.
    bits[:, :, 3, 1] = True
    exits[:, :, 3] = [42, 46]
    for path in range(5):
        for post in range(5):
            bits[path, post, :2, (path + post) % 2] ^= True
            exits[path, post, : post // 2, :] = 46
    bits[1, 4, :3] = truth[:3]
    exits[1, 4, :3] = 46
    exits[2, 3, 0, :] = 51
    exits[2, 3, 1, 0] = 46
    return bits, exits, truth, allowed


class TestCrossGrade(unittest.TestCase):
    def test_every_cell_against_scalar_counts(self):
        bits, exits, truth, allowed = panel()
        report = summarize(bits, exits, truth, allowed)
        self.assertEqual(json.loads(json.dumps(report)), report)
        self.assertIs(report["winAll"], True)
        self.assertIs(report["lessWorkDirect"], True)
        self.assertIs(report["leaveOneOutDirect"], True)
        for path in range(5):
            for post in range(5):
                answers = bits[path, post]
                layers = exits[path, post]
                expected = dict.fromkeys(
                    (
                        "hits",
                        "both",
                        "work",
                        "fixed",
                        "lost",
                        "earlier",
                        "later",
                        "eligibleWrong46",
                    ),
                    0,
                )
                for pair in range(len(truth)):
                    count = 0
                    for side in (0, 1):
                        pos = pair, side
                        ok = answers[pos] == truth[pos]
                        previous = bits[0, post][pos] == truth[pos]
                        layer = int(layers[pos])
                        count += int(ok)
                        expected["hits"] += int(ok)
                        expected["work"] += {42: 0, 46: 4, 51: 9}[layer]
                        expected["fixed"] += int(ok and not previous)
                        expected["lost"] += int(previous and not ok)
                        expected["earlier"] += int(layer < exits[0, post][pos])
                        expected["later"] += int(layer > exits[0, post][pos])
                        expected["eligibleWrong46"] += int(
                            allowed[pos] and layer == 46 and not ok
                        )
                    expected["both"] += int(count == 2)
                for key, value in expected.items():
                    self.assertEqual(report[key][path][post], value, (key, path, post))
                if path in (0, 3):
                    leads = []
                    for omit in range(-1, len(truth)):
                        keep = np.arange(len(truth)) != omit
                        a = int((bits[1, 4, keep] == truth[keep]).sum())
                        b = int((answers[keep] == truth[keep]).sum())
                        leads.append(a - b)
                    self.assertEqual(
                        report["worstCaseLeadDirect"][path // 3][post], min(leads)
                    )
        self.assertEqual(report["work"][1][4], 28)
        self.assertEqual(report["eligibleWrong46"][1][4], 0)
        self.assertEqual(report["worstCaseLeadDirect"], [[1] * 5] * 2)
        self.assertEqual(
            report,
            summarize(
                bits[..., ::-1], exits[..., ::-1], truth[:, ::-1], allowed[:, ::-1]
            ),
        )

    def test_two_hits_from_one_pair_are_not_robust(self):
        bits, exits, truth, allowed = panel()
        bits[3, 0] = bits[1, 4]
        bits[3, 0, 2] ^= True
        report = summarize(bits, exits, truth, allowed)
        self.assertTrue(report["winAll"])
        self.assertTrue(report["lessWorkDirect"])
        self.assertFalse(report["leaveOneOutDirect"])
        self.assertEqual(report["worstCaseLeadDirect"][1][0], 0)

    def test_strict_ties_and_independent_criteria(self):
        bits, exits, truth, allowed = panel()
        exits[2, 4] = exits[1, 4]
        bits[4, 1] = bits[1, 4]
        report = summarize(bits, exits, truth, allowed)
        self.assertFalse(report["winAll"])
        self.assertTrue(report["lessWorkDirect"])
        self.assertTrue(report["leaveOneOutDirect"])
        bits[4, 1, 0, 0] ^= True
        exits[0, 2] = exits[1, 4]
        report = summarize(bits, exits, truth, allowed)
        self.assertTrue(report["winAll"])
        self.assertFalse(report["lessWorkDirect"])
        self.assertTrue(report["leaveOneOutDirect"])

    def test_single_pair_cannot_pass_deletion(self):
        bits, exits, truth, allowed = panel()
        report = summarize(bits[:, :, :1], exits[:, :, :1], truth[:1], allowed[:1])
        self.assertTrue(report["winAll"])
        self.assertFalse(report["leaveOneOutDirect"])

    def test_shapes_masks_and_shared_exits(self):
        b, e, t, a = panel()
        for args in (
            (b.astype(int), e, t, a),
            (b, e.astype(np.int32), t, a),
            (b, e, t.astype(int), a),
            (b, e, t, a.astype(int)),
            (b[:4], e[:4], t, a),
            (b, e[:, :4], t, a),
            (b, e, t[:3], a),
            (b, e, t, a[:, :1]),
            (b[:, :, :0], e[:, :, :0], t[:0], a[:0]),
        ):
            with self.assertRaises(ValueError):
                summarize(*args)
        for which, index, value in (
            (0, (2, 3, 3, 1), False),
            (1, (4, 4, 3, 1), 51),
            (1, (0, 1, 3, 0), 46),
            (1, (0, 2, 0, 0), 48),
            (1, (slice(None), slice(None), 1, 0), 42),
            (3, (0, 1), False),
        ):
            args = panel()
            args[which][index] = value
            with self.assertRaises(ValueError):
                summarize(*args)
