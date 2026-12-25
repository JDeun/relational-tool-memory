"""No checkpoint or saved data: verify a fully synthetic eight-fold trace."""

import json
import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_switch_replay as replay
    from rtm_repair_memodaydory_head_toy import fixture
    from rtm_repair_memodaydory_model import Dory
    from rtm_repair_memodaydory_switch_fit import fit, stack
    from rtm_repair_memodaydory_switch_pass import fold


@unittest.skipIf(torch is None, "requires torch")
class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(990735)
        cls.xs = np.array([np.sort(rng.choice(8, 6, replace=False)) for _ in range(8)])
        cfg, w, *_ = fixture(torch.float32, 990736)
        net = Dory(cfg, w)
        archive = rng.normal(size=(5, 8, 6, 2, 2, 8)).astype(np.float32)
        labels = rng.integers(0, 2, (8, 6, 2)).astype(bool)
        cls.heads = stack([fit(archive, labels, i, cls.xs[i]) for i in range(8)])
        cls.h = archive[0]
        cls.raw = stack(
            [fold(net, torch.from_numpy(cls.h), cls.heads, i, k=4) for i in range(8)]
        )

    def run_check(self, raw=None, heads=None):
        with patch.object(replay, "contexts", return_value=self.xs):
            return replay.verify(
                self.raw if raw is None else raw,
                self.heads if heads is None else heads,
                self.h,
            )

    def test_complete_replay(self):
        report = self.run_check()
        json.dumps(report, allow_nan=False)
        self.assertTrue(report["restored"])
        self.assertEqual(report["gate"]["zero"]["crossingRows"], 0)
        self.assertEqual(sum(report["choice"]["positive"]), 192)
        self.assertEqual(report["changedSelection"]["restored"], 0)
        for g in report["gate"].values():
            self.assertLessEqual(g["crossingRows"], g["changedRows"])
            self.assertLessEqual(g["changedRows"], 192)

    def test_persisted_fields_only(self):
        from rtm_repair_memodaydory_switch_study import measure

        d = measure(self.raw, self.heads)
        json.dumps(d, allow_nan=False)
        self.assertNotIn("slots", d["effects"]["zero"])
        self.assertEqual(d["effects"]["restored"]["slots"]["changed"], 0)
        self.assertEqual(sum(d["byChoice"]), 192)

    def test_prior_and_wrong_source(self):
        for key in (
            "edited_mass",
            "active_vote",
            "withdrawn_trust",
            "restored_prob",
            "active_coeff",
            "labels",
        ):
            modified = self.heads[key].copy()
            modified.flat[0] = (
                1 - modified.flat[0] if key == "labels" else modified.flat[0] + 0.3
            )
            with self.subTest(key=key), self.assertRaises(ArithmeticError):
                self.run_check(heads={**self.heads, key: modified})
        h = self.h.copy()
        h[:, :, :, :] = h[:, :, ::-1]
        with (
            patch.object(replay, "contexts", return_value=self.xs),
            self.assertRaises(ArithmeticError),
        ):
            replay.verify(self.raw, self.heads, h)

    def test_modified_traces(self):
        for key in (
            "edited_middle",
            "positive_signal",
            "fixedK_weights",
            "withdrawn_slots",
            "restored_query",
            "zero_pre",
            "positive_h13",
            "positive_delta",
            "positive_choice",
            "bits",
        ):
            modified = self.raw[key].copy()
            modified.flat[0] = (
                1 - modified.flat[0] if key == "bits" else modified.flat[0] + 1
            )
            with self.subTest(key=key), self.assertRaises(ArithmeticError):
                self.run_check(raw={**self.raw, key: modified})

    def test_selection_bank(self):
        ids = self.raw["bank_indices"].copy()
        ids[0, 0, 1] = ids[0, 0, 0]
        with self.assertRaises(ValueError):
            self.run_check(raw={**self.raw, "bank_indices": ids})

    def test_gate_crossings(self):
        z = np.tile([0, 1, -2, 3, -1], (2, 3, 3, 1))
        d = np.zeros_like(z)
        d[0, 0, 0, :] = [1, -2, -1, 2, 1]
        d[1, 1, 1, 2] = 4
        r = replay._gate(z, d)
        self.assertEqual((r["entered"], r["exited"], r["crossingRows"]), (2, 1, 2))
        self.assertEqual(r["maxRemainder"], 4)

    def test_empty_posterior(self):
        w, sign = replay._predict({}, 5)
        np.testing.assert_array_equal(w, np.full(16, 1 / 16))
        np.testing.assert_array_equal(sign, np.zeros(2))
