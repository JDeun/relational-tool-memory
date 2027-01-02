"""Independent check of a two-constraint witness using the saved decimal coefficients."""

import json
import unittest
from fractions import Fraction
from pathlib import Path


def check_witness(rows, index):
    usual = rows["usual/alarm/all"][index]
    shifted = rows["shifted/alarm/fault"][index]
    # 3/4 * (internal - F) + 1/4 * (internal - first) in Brier gains.
    q = [
        (3 * (a - b) + c - d) / 4
        for a, b, c, d in zip(usual[0], usual[7], shifted[0], shifted[5], strict=True)
    ]
    assert len(q) == 49
    bound = q[0]
    for b, a in zip(q[1:25], q[25:], strict=True):
        choices = [Fraction(0), b + a]
        if a < 0 and 0 < -b / (2 * a) < 1:
            choices.append(-b * b / (4 * a))
        bound += max(choices)
    return bound


class TestTwoConstraints(unittest.TestCase):
    def test_incompatibility(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "research/results/rtm-autoresearch-5295-agreement-bound.json"
        )
        d = json.loads(path.read_text(), parse_float=Fraction)
        self.assertEqual(d["arms"], ["Qwen4476", "Gemma4476"])
        self.assertEqual(
            [d["methods"][i] for i in (0, 5, 7)], ["internal", "first", "F"]
        )
        for j in range(2):
            top = check_witness(d["coefficients"], j)
            self.assertIsInstance(top, Fraction)
            self.assertLess(top, Fraction(-4, 10**6))
