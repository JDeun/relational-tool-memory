import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_profile as study


class TestProfiles(unittest.TestCase):
    def test_cases(self):
        for r in (0, 1):
            case = (0, 1, r, 0)
            for i, (x, y) in enumerate(study.SIZES):
                rows = study.records(case, "agree", i)
                self.assertEqual(len(rows), 2 * (x + y) + 1)
                c = study.writer.counts(rows).numpy()
                np.testing.assert_array_equal(c[:, [r, 1 - r]], np.diag([x, y]))
                conflict = study.records(case, "conflict", i)
                self.assertEqual(len(conflict), 17)
                np.testing.assert_array_equal(
                    study.writer.counts(conflict).numpy()[:, [r, 1 - r]],
                    [[4 - i, i], [i, 4 - i]],
                )

    def test_variants(self):
        rows = study.records((1, 1, 0, 1), "agree", 1)
        c = study.writer.counts(rows).numpy()
        for k, b in zip(study.CHECKS, study.variants(rows), strict=True):
            np.testing.assert_array_equal(
                study.writer.counts(b).numpy(), c[:, ::-1] if k == "swap" else c
            )
        with self.assertRaises(ValueError):
            study.records((1, 1, 0, 1), "conflict", 5)
