"""Small artificial panels for the R9525 independent audit."""

import unittest

import numpy as np
import rtm_repair_memodayearlygate_verify as v
from rtm_repair_memodayearlygate_policy import decode

eq = np.testing.assert_array_equal


def sample():
    rng = np.random.default_rng(509)
    raw = {key: rng.normal(size=(2, 64, 4, 6)).astype(np.float32) for key in "xzh"}
    raw.update(
        shifted=rng.normal(size=(2, 9, 64, 4, 6)).astype(np.float32),
        unbound=np.zeros((24, 3)),
        errors=np.zeros((16, 8, 2)),
        lengths=np.ones((16, 2), int),
        neutral=np.asarray(0),
    )
    raw["shifted"][:, 4] = np.stack([raw[k].mean(0) for k in "zh"])
    head = {}
    for name in ("avgX", "avgZ", "tail", "relevant"):
        head[name + "_w"] = rng.normal(size=(2, 6))
        head[name + "_loc"] = rng.normal(size=(2, 6))
        head[name + "_sd"] = rng.uniform(0.5, 2, size=(2, 6))
        head[name + "_bias"] = rng.normal(size=2)
    return raw, head


class Audit(unittest.TestCase):
    def test_original_hidden_states_and_neutral_checks(self):
        raw, _ = sample()
        self.assertTrue(v.capture(raw, 6))
        raw["unbound"][2, 1] = 1
        self.assertFalse(v.capture(raw, 6))
        raw["unbound"][2, 1] = 0
        raw["shifted"][0, 4, 0, 0, 0] += 1
        self.assertFalse(v.capture(raw, 6))
        raw["errors"][0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            v.capture(raw, 6)

    def test_reconstruct_and_reject_misassigned_predictions(self):
        raw, head = sample()
        policy = {k: a[None] for k, a in decode(raw, head, head).items()}
        self.assertLess(max(v.check_policy(raw, head, head, policy, 0)), 1e-10)
        policy["opened"][0, 0, 4, 0, 0] ^= True
        with self.assertRaises(AssertionError):
            v.check_policy(raw, head, head, policy, 0)

    def test_preserve_coverage_by_language(self):
        facts = np.ones((16, 16, 2), int)
        open_ = np.zeros((2, 9, 16, 16), bool)
        open_[0, :, :, 0:4] = True
        open_[1, :, :, 4:8] = True
        mask = np.zeros((16, 16), bool)
        mask[:, 0:4] = True
        mask[:, 4:6] = True
        truth = np.ones((2, 2, 32), int)
        out = v.matched(
            open_, np.zeros_like(mask), mask, facts, truth, np.zeros_like(truth)
        )
        eq(out[0, 0], 8)
        eq(out[1, 0], 4)
        eq(out[0, 1], 4)
        eq(out[1, 1], 2)

    def test_strict_maintenance_and_shared_loss(self):
        s = {
            "gain": np.full((2, 3, 2, 10), 8.0),
            "ci": np.ones((2, 3, 2, 10, 2)),
            "restored": True,
            "selectionGain": np.full((2, 2), 8.0),
            "selectionCI": np.ones((2, 2, 2)),
            "maintained": [False, True],
            "effective": [True, True],
            "superior": [False, False],
            "selective": np.ones((2, 2), bool),
        }
        s["ci"][0, 0, 0, 1, 0] = -8
        s["gain"][1, 0, 1, 9] = -1.1
        v.gates(s)
        s["gain"][1, 0, 1, 9] = -1
        with self.assertRaises(AssertionError):
            v.gates(s)
