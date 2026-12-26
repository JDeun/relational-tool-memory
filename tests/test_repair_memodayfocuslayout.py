"""Synthetic projection and efficiency checks for the R9292 layout comparison."""

import unittest

import numpy as np
from rtm_repair_memodayfocuscost_measure import describe, project
from rtm_repair_memodayfocuslayout_score import rules

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


@unittest.skipIf(torch is None, "Requires torch")
class ProjectionLayout(unittest.TestCase):
    def test_projection_preserves_all_rows_and_reports_first_input(self):
        hidden = (
            torch.arange(512 * 3, dtype=torch.float32)
            .reshape(64, 2, 4, 3)
            .transpose(0, 1)
        )
        self.assertFalse(hidden.is_contiguous())
        weight = torch.tensor([[1.0, 0.0], [-1.0, 3.0], [2.0, -1.0]])
        a, b, c = hidden.unbind(-1)
        expected = torch.stack((a - b + 2 * c, 3 * b - c), dim=-1)
        for arm, shapes in (
            (0, [(2, 64, 4, 3)]),
            (7, [(512, 3)]),
            (8, [(256, 3), (256, 3)]),
        ):
            with self.subTest(arm=arm):
                inputs = []

                def down(v, record=inputs):
                    record.append(v)
                    return v @ weight

                actual, first = project(down, hidden, arm)
                self.assertTrue(torch.equal(actual, expected))
                self.assertEqual([tuple(v.shape) for v in inputs], shapes)
                self.assertIs(first, inputs[0])
                if arm == 0:
                    self.assertIs(first, hidden)
                    self.assertEqual(describe(first), [(2, 64, 4, 3), (12, 24, 3, 1)])
                else:
                    self.assertTrue(all(v.is_contiguous() for v in inputs))
                    self.assertTrue(
                        torch.equal(torch.cat(inputs), hidden.reshape(512, 3))
                    )
                    self.assertEqual(
                        describe(first), [(0, 0, *shapes[0]), (0, 0, 3, 1)]
                    )

    def test_describe_preserves_transposed_strides(self):
        matrix = torch.arange(15).reshape(3, 5).T
        self.assertEqual(describe(matrix), [(0, 0, 5, 3), (0, 0, 1, 5)])

    def test_score_only_arm_is_not_a_projection(self):
        with self.assertRaises(ValueError):
            project(torch.neg, torch.ones(2, 3), 6)


class ProjectionRules(unittest.TestCase):
    def setUp(self):
        # The unsplit layout and the score-only calculation are diagnostics.
        self.ci = np.array(
            [[0.01, 0.2], [-0.2, 0.1]] + [[1.01, 1.3]] * 4 + [[-0.1, 0.2]]
        )
        self.elapsed = np.array(
            [1000, 300, 400, 500, 600, 700, 950, 990, 900], np.int64
        )

    def check_flags(self, superior, reduced, stable=True):
        result = rules(stable, self.ci, self.elapsed)
        self.assertEqual(bool(result["superior"]), superior)
        self.assertEqual(bool(result["reduced"]), reduced)

    def test_unstable_state_prevents_both_claims(self):
        self.check_flags(False, False, stable=False)

    def test_each_direct_lower_limit_must_exceed_one(self):
        for j in range(2, 6):
            for low in (0.99, 1.0, np.nextafter(1.0, np.inf)):
                with self.subTest(contrast=j, low=low):
                    self.ci[j, 0] = low
                    self.check_flags(low > 1, True)
            self.ci[j, 0] = 1.01

    def test_split_time_saving_includes_exactly_ten_percent(self):
        for ns in (899, 900, 901):
            with self.subTest(ns=ns):
                self.elapsed[8] = ns
                self.check_flags(True, ns <= 900)

    def test_saving_requires_strictly_positive_lower_limit(self):
        for low in (-0.01, 0.0, 0.001):
            with self.subTest(low=low):
                self.ci[0, 0] = low
                self.check_flags(True, low > 0)
