"""Timing audit on two synthetic streams with one shared policy transition."""

import unittest

import numpy as np
from rtm_repair_memoquotanow_verify import verify
from test_repair_memoquotaaudit_verify import fixture


def synthetic():
    x, old = fixture()
    # Invert the one-step transition to get the pre-transition beliefs.
    for key in ("posterior", "shared", "choices"):
        x["now_" + key] = x[key].copy()
        x["now_" + key][:, :-1] = x[key][:, 1:]
    x["now_posterior"][:, :-1] = (x["now_posterior"][:, :-1] - 1 / 8) / (3 / 4)
    x["now_actions"] = x["actions"].copy()
    x["actions"][:, 1, :, 5, 0] = [0, 1]
    z = {k: old[k] for k in ("kind", "state", "mode", "auditMode")}
    correct = np.stack([old["correct"], old["correct"]])
    correct[0, :, 1, :, 5, 0] = False
    effect = np.array(
        [
            [
                [1 / 3, 1 / 4, 3 / 4, 1 / 2],
                [0, 1 / 4, 3 / 4, 1 / 2],
                [0, -1 / 2, 0, -1 / 4],
            ],
            [
                [1 / 3, 1 / 4, 3 / 4, 1 / 2],
                [0, -3 / 4, -1 / 4, -1 / 2],
                [0, -1 / 2, 0, -1 / 4],
            ],
        ]
    )
    by_change = np.stack([old["byChange"], old["byChange"]])
    by_change[0, 0, 5, 0] = 16 / 20
    by_change[0, 1, 5, 0] = 0
    z.update(
        correct=correct,
        approved=np.stack([old["approved"]] * 2),
        accuracy=correct.mean((1, 2, 3)),
        approval=np.stack([old["approval"]] * 2),
        byKind=correct.mean((2, 3)),
        byChange=by_change,
        usage=np.stack(
            (
                old["usage"],
                np.array(
                    [
                        np.bincount(column + 1, minlength=3) / 12
                        for column in x["now_choices"].reshape(-1, 6).T
                    ]
                ),
            )
        ),
        differences=effect,
        delta=effect.mean(0),
        interval=np.stack([effect.min(0), effect.max(0)], axis=-1),
        recovery=np.array([1.0, 0.0, 0.0]),
        **{"pass": np.array([True, False]), "internal": np.array([True, False])},
    )
    return x, z


class TestTimingReplay(unittest.TestCase):
    def test_same_stream_effects(self):
        x, z = synthetic()
        result = verify(x, z)
        self.assertEqual(set(result), z.keys() - {"state", "kind", "mode", "auditMode"})
        np.testing.assert_array_equal(result["pass"], [True, False])
        np.testing.assert_array_equal(result["internal"], [True, False])

    def test_no_new_final_information(self):
        x, z = synthetic()
        # This changes the quantity but leaves approval and correctness intact.
        x["now_actions"][0, -1, 7, 3, 0, 1] = 2
        with self.assertRaisesRegex(AssertionError, "final-block"):
            verify(x, z)
        x, z = synthetic()
        x["now_actions"][0, 0, 7, 1, 0, 1] = 2
        with self.assertRaisesRegex(AssertionError, "Fixed controllers"):
            verify(x, z)

    def test_invalid_timing_and_summaries(self):
        for key in (
            "posterior",
            "now_posterior",
            "now_choices",
            "byChange",
            "recovery",
            "usage",
            "interval",
            "delta",
            "pass",
            "internal",
        ):
            x, z = synthetic()
            target = x[key] if key in x else z[key]
            target.flat[0] = 0 if target.flat[0] else 1
            with self.subTest(field=key), self.assertRaises(AssertionError):
                verify(x, z)


if __name__ == "__main__":
    unittest.main()
