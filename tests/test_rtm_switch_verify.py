"""Hand-derived fixtures for both probe signs, including cross-panel transfers."""

import unittest

from research.evaluations.rtm_switch_verify import direct, verify


def _group(d, index):
    sign = "-" if index % 2 else ""
    c = index + 1
    inputs = [f"{sign}{d}.10{c}", f"{sign}{d}.19{c}", f"{d}.11{c}", f"-{d}.21{c}"]
    replies = (("1", "1"), ("2", "2"), ("1", "19"), ("11", "2"))
    observed = [
        [f"{sign}{d}.{frac}" for frac in replies[s ^ (index % 2)]] for s in range(4)
    ]
    answers = [
        [f"{d}.1", f"-{d}.3"],
        [f"{d}.2", f"-{d}.2"],
        [f"{d}.11", f"-{d}.22"],
        [f"{d}.12", f"-{d}.21"],
    ]
    return {
        "inputs": inputs,
        "observed": observed,
        "answers": answers,
        "choices": [
            [answers[i][0] for i in (0, 2, 3, 1)],
            [answers[i][1] for i in (1, 3, 2, 0)],
        ],
        "edits": [
            [answers[i], answers[j]] for i, j in ((2, 1), (3, 0), (0, 3), (1, 2))
        ],
    }


def _fixture():
    return {
        "train": [_group(1, i) for i in range(6)],
        "A": [_group(5, i) for i in range(4)],
        "B": [_group(8, i) for i in range(4)],
    }


class SwitchVerifyTests(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(
            verify(_fixture()),
            {"groups": 14, "inputs": 56, "states": 56, "edits": 112, "answers": 112},
        )

    def test_all_donor_pairs(self):
        for sign in range(2):
            base, donor = _group(5, sign), _group(8, 1 - sign)
            for i, obs in enumerate(base["observed"]):
                self.assertEqual(direct(base["inputs"], obs), base["answers"][i])
                for j, other in enumerate(donor["observed"]):
                    for axis, expected in enumerate(
                        ((j & 2) | (i & 1), (i & 2) | (j & 1))
                    ):
                        actual = direct(
                            base["inputs"], obs, donor["inputs"][:2], other, axis
                        )
                        self.assertEqual(actual, base["answers"][expected])

    def test_invalid_probe_history_or_axis(self):
        group = _group(1, 0)
        for replies in (["1.1"], ["1.2", "1.19"], ["1.10", "1.1"]):
            with self.assertRaises(ValueError):
                direct(group["inputs"], replies)
        for axis in (True, -1, 2, 1):
            with self.assertRaises(ValueError):
                direct(group["inputs"], group["observed"][0], axis=axis)

    def test_bad_reference(self):
        for key in ("observed", "answers", "choices", "edits"):
            protocol = _fixture()
            protocol["A"][1][key].reverse()
            with self.assertRaises(ValueError):
                verify(protocol)

    def test_disjointness_orientation_and_ranges(self):
        for bad in (_group(5, 0), _group(5, 1), _group(7, 2)):
            protocol = _fixture()
            protocol["A"][2] = bad
            with self.assertRaises(ValueError):
                verify(protocol)

    def test_input_format(self):
        for k, bad in enumerate(("+5.101", "5.181", "5.191", "5.211")):
            protocol = _fixture()
            protocol["A"][0]["inputs"][k] = bad
            with self.assertRaises(ValueError):
                verify(protocol)
