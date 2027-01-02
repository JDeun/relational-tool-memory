"""Synthetic action invariance and paired encoder comparisons for R8061."""

import unittest

import numpy as np
from rtm_repair_memoquotanear_verify import verify
from rtm_repair_memoquotapair_score import evaluate
from rtm_repair_memoquotause_policy import design
from test_repair_memoquotapair_verify import paired


def fixture():
    old_d, old_y, baseline, d, y, _ = paired()
    old_z = evaluate(old_d, old_y, design(old_d), baseline)
    z = evaluate(d, y, design(d), old_z)
    return old_d, old_y, old_z, d, y, z


class TestNearReplay(unittest.TestCase):
    def test_gain_is_relative_to_the_previous_slot(self):
        result = verify(*fixture())
        np.testing.assert_array_equal(result["gain"], np.array([13, 12]) / 256)
        np.testing.assert_array_equal(result["improve"], [True, False])

    def test_same_scores_do_not_excuse_changed_controls(self):
        for arm in (1, 2, 9):
            for field in (0, 1):
                old_d, old_y, old_z, d, y, z = fixture()
                y["pred"][1, :, arm, field] += 1
                changed = evaluate(d, y, design(d), old_z)
                with self.subTest(arm=arm, field=field):
                    np.testing.assert_array_equal(changed["checks"], z["checks"])
                    with self.assertRaises(AssertionError):
                        verify(old_d, old_y, old_z, d, y, changed)

    def test_inherited_gates_and_replay(self):
        for name in ("use_pass", "gain", "improve", "table", "checks"):
            args = fixture()
            saved = args[-1][name]
            saved.flat[0] = 1 if saved.flat[0] == 0 else 0
            with self.subTest(name=name), self.assertRaises(AssertionError):
                verify(*args)


if __name__ == "__main__":
    unittest.main()
