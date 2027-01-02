"""Synthetic replay of each one-report scenario, including its ordered target subset."""

import unittest

import numpy as np
import rtm_exemplar_risk as risk


def fixture():
    rng = np.random.default_rng(5931)
    prob = rng.random((2, 10, 3, 24, 4, 2, 3))
    before = rng.random((2, 1, 1, 24, 4, 1, 3))
    prob[:, -1:] = before
    prob[:, :, 2:] = before
    bits = np.stack([rng.permutation(4) < 2 for _ in range(24)])
    return prob, {"reply": bits.copy(), "truth": bits.copy()}


def reference(prob, events, assumed, error):
    # Scalar loop over the scenarios, simulated faults and ordered held items.
    loss = np.zeros((2, 10, 24))
    changed = np.zeros((2, 10), dtype=int)
    for tool, observation in np.ndindex(24, 4):
        targets = list(range(4))
        targets.remove(observation)
        for slot, item in enumerate(targets):
            conditional = prob[:, :, assumed, tool, observation, :, slot]
            changed += conditional[:, :, 0] != conditional[:, :, 1]
            for report in (0, 1):
                valid = (report == 0) == events["reply"][tool, observation]
                weight = (1 - error) if valid else error
                target = float(events["truth"][tool, item])
                loss[:, :, tool] += weight * (conditional[:, :, report] - target) ** 2
        loss[:, :9, tool] += 0.04
    return loss / 12, changed


class ExemplarRiskTest(unittest.TestCase):
    def test_explicit_report_integration_and_paired_units(self):
        prob, events = fixture()
        r = risk.aggregate({"prob": prob}, events)
        self.assertEqual(r["tool"].shape, (2, 10, 3, 24))
        for i, rate in enumerate((0, 0.25, 0.5)):
            expected, changed = reference(prob, events, i, rate)
            np.testing.assert_allclose(r["tool"][:, :, i], expected, atol=1e-14, rtol=0)
            np.testing.assert_allclose(r["cost"][:, :, i], expected.mean(axis=-1))
            d = expected - expected[:, :1]
            np.testing.assert_allclose(r["delta"][:, :, i], d.mean(-1), atol=1e-14)
            np.testing.assert_allclose(
                r["se"][:, :, i], d.std(-1, ddof=1) / np.sqrt(24), atol=1e-14, rtol=0
            )
            np.testing.assert_array_equal(r["changed"][:, :, i], changed)
            np.testing.assert_array_equal(r["restored"][:, :, i], changed)
        trust, _ = reference(prob, events, 0, 0.25)
        np.testing.assert_allclose(r["trustTool"], trust)
        np.testing.assert_allclose(r["trustCost"], trust.mean(-1))
        d = trust - r["tool"][:, :, 1]
        np.testing.assert_allclose(r["trustDelta"], d.mean(-1), atol=1e-14)
        np.testing.assert_allclose(
            r["trustSE"], d.std(-1, ddof=1) / np.sqrt(24), atol=1e-14
        )
        np.testing.assert_array_equal(r["restoreError"], 0)

    def test_ignored_report_charges_exactly_one_fee(self):
        prob, events = fixture()
        out = risk.aggregate({"prob": prob}, events)
        np.testing.assert_allclose(
            out["tool"][:, :9, 2] - out["tool"][:, 9:, 2], 0.04 / 3, atol=1e-14
        )
        np.testing.assert_array_equal(out["changed"][:, :, 2], 0)
        np.testing.assert_array_equal(out["changed"][:, 9], 0)

    def test_joint_gate_requires_every_control_rate_and_model(self):
        prob, events = fixture()
        prob.fill(0.5)
        for i in range(4):
            remaining = np.delete(events["truth"], i, axis=1)
            prob[:, 0, :2, :, i] = remaining[:, None, :]
        result = risk.aggregate({"prob": prob}, events)
        self.assertTrue(result["candidate"])
        np.testing.assert_array_equal(result["qualified"], True)
        # A single tied control on model 1 and noisy reports fails the joint gate.
        prob[1, 2, 1] = prob[1, 0, 1]
        result = risk.aggregate({"prob": prob}, events)
        self.assertFalse(result["candidate"])
        np.testing.assert_array_equal(
            result["qualified"], [[True, True], [True, False]]
        )

    def test_no_report_selection_from_other_scenarios(self):
        prob, events = fixture()
        unchanged = risk.aggregate({"prob": prob}, events)
        for t, i in np.ndindex(24, 4):
            # At zero error the branch contradicting this observation is invisible.
            wrong_slot = int(events["reply"][t, i])
            prob[:, :9, 0, t, i, wrong_slot] = 0.0
        new = risk.aggregate({"prob": prob}, events)
        np.testing.assert_array_equal(new["tool"], unchanged["tool"])
        self.assertTrue((new["trustTool"] != unchanged["trustTool"]).any())

    def test_rejects_leaks_and_bad_events(self):
        prob, events = fixture()
        for arm, q in ((9, 0), (2, 2)):
            bad = prob.copy()
            bad[0, arm, q, 0, 0, 1, 0] = 0
            with self.assertRaises(ValueError):
                risk.aggregate({"prob": bad}, events)
        for truth in (
            ~events["truth"],
            np.zeros((24, 4), bool),
            events["truth"][:, :3],
        ):
            with self.assertRaises(ValueError):
                risk.aggregate({"prob": prob}, {**events, "truth": truth})
        prob[1, 0, 1, 2, 0, 1, 1] = np.nan
        with self.assertRaises(ValueError):
            risk.aggregate({"prob": prob}, events)
