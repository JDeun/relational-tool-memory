"""Quantity-only schedule changes with synthetic counterfactual outcomes."""

import unittest

import numpy as np
from rtm_repair_memoquotabatch_verify import _schedule, verify
from rtm_repair_memoquotapair_score import evaluate
from rtm_repair_memoquotause_policy import design
from test_repair_memoquotanear_verify import fixture


def inputs():
    old_d, old_y, old_z, d, y, _ = fixture()
    rng = np.random.default_rng(8067)
    old_d["steps"] = (
        np.vstack([rng.permutation(64) for _ in range(8)])
        .reshape(4, 2, 8, 8)
        .transpose(0, 2, 1, 3)
        .reshape(64, 8)
    )
    old_d["task"] = np.tile([0, 1], 32)
    d["steps"] = old_d["steps"].copy()
    d["task"] = old_d["task"].copy()
    # Each contiguous eight-row block contains two complete duplicate pairs.
    d["steps"][1::2] = np.tile(np.arange(64).reshape(8, 8), (4, 1))
    # The trained output projection is free to change in this intervention.
    y["pred"][1, :, 9] = [0, 2]
    return old_d, old_y, old_z, d, y, evaluate(d, y, design(d), old_z)


class TestQuantityBatchReplay(unittest.TestCase):
    def test_replay_preserves_the_new_schedule(self):
        args = inputs()
        before = args[3]["steps"].copy()
        result = verify(*args)
        np.testing.assert_array_equal(result["gain"], np.array([13, 12]) / 256)
        np.testing.assert_array_equal(result["improve"], [True, False])
        np.testing.assert_array_equal(args[3]["steps"], before)

    def test_schedule_uses_northern_public_fields_only(self):
        prior, _, _, d, _, _ = inputs()
        names = (
            "transport",
            "site",
            "preferred",
            "past",
            "current",
            "probe",
            "reliability",
        )
        public = {k: d[k][:64] for k in names}
        public.update(task=d["task"], steps=d["steps"])
        _schedule({k: prior[k] for k in ("task", "steps")}, public)
        # Moving a public receipt splits its group despite unchanged row IDs.
        for name in ("past", "reliability"):
            public[name] = public[name].copy()
            public[name][[2, 15]] = public[name][[15, 2]]
        with self.assertRaisesRegex(ValueError, "Split duplicate"):
            _schedule(prior, public)

    def test_refuse_split_pairs_and_wrong_batch_composition(self):
        prior, _, _, d, _, _ = inputs()
        steps = d["steps"]
        steps[1, 2], steps[3, 2] = steps[3, 2], steps[1, 2]
        with self.assertRaisesRegex(ValueError, "Split duplicate"):
            _schedule(prior, d)
        # Move an entire pair in exchange for two singletons.
        d = inputs()[3]
        steps = d["steps"]
        steps[1, 2:4], steps[3, :2] = steps[3, :2].copy(), steps[1, 2:4].copy()
        with self.assertRaisesRegex(ValueError, "two pairs"):
            _schedule(prior, d)

    def test_other_changes_are_rejected(self):
        for changed in ("lane", "epoch", "site", "task", "weight", "off", "gain"):
            args = inputs()
            d, y, z = args[3:]
            steps = d["steps"]
            if changed == "lane":
                steps[62] = steps[62, ::-1].copy()
            elif changed == "epoch":
                steps[63] = steps[61]
            elif changed == "site":
                steps[31, 0] = 64
            elif changed == "task":
                d["task"][47] = 0
            elif changed == "weight":
                d["weight"][0] = 0
            elif changed == "off":
                y["pred"][1, 0, 1, 1] = 2
            else:
                z["gain"][1] = 1
            with self.subTest(change=changed), self.assertRaises(AssertionError):
                verify(*args)


if __name__ == "__main__":
    unittest.main()
