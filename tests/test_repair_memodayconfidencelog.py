"""R9360–64. Freeze confidence before probing and replay corrections separately."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayconfidencelog_fit as m

eq = np.testing.assert_array_equal
close = np.testing.assert_allclose


def _apply(bank, live):
    return m.apply(
        bank["totals"],
        live["first"],
        live["probe"][..., 2, :],
        live["last"][..., 2],
        live["group"],
    )


class CellBoundaryTest(unittest.TestCase):
    def test_repeat_status_margin_boundary_and_capped_minority(self):
        totals = np.zeros((1, 2, 32), np.int64)
        totals[:, 0] = -10
        totals[0, 1, :8] = [6, 4, 6, 6, 6, 4, 8, 6]
        group = np.arange(32)[None] < 16
        probe = np.zeros((1, 1, 2, 32), np.int8)
        probe[..., :7] = [1, -1, -1, 1, 1, -1, 1]
        first = probe.copy()
        first[0, 0, 1, 2] = 1
        last = np.full((1, 1, 2), 2, np.int64)
        sign, cell = m.apply(totals, first, probe, last, group)
        # Four recent and three old votes. Site 7 follows the recent majority,
        # while a zero recent sum at site 8 leaves the old choice intact.
        eq(sign[0, 0, 0, :9], [1, -1, -1, 1, 1, -1, 1, 1, -1])
        eq(sign[:, :, 0], sign[:, :, 1])
        state, disagree, retained, minority, strong = np.unravel_index(
            cell, (4, 2, 2, 3, 2)
        )
        eq(state[0, 0, :, 2], [2, 3])
        eq(state[..., 0], 1)
        eq(state[..., 7:], 0)
        eq(disagree[..., :8], 1)
        eq(disagree[..., 8:], 0)
        eq(retained, sign == -1)
        eq(minority, 2)
        eq(strong[0, 0, 0, :9], [1, 0, 1, 1, 1, 0, 1, 1, 0])


class ConfidenceLogTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit = m.read(9360)
        cls.bank = m.read(9361)
        cls.live = m.read(9362)
        cls.score = m.read(9363)

    def test_only_previous_strict_target_replies_calibrate_the_table(self):
        bank, live = m.previous.read(9356), m.previous.read(9357)
        sign, cell = _apply(bank, live)
        eq(sign, live["sign"][..., 2, :])
        correct = sign == bank["truth"][:, :, None]
        counts = np.zeros((2, 96), np.int64)
        np.add.at(counts, (correct.astype(int), cell), 1)
        n, success = counts.sum(axis=0), counts[1]
        self.assertEqual(n.sum(), 128 * 6 * 3 * 32)
        eq(self.fit["n"], n)
        eq(self.fit["success"], success)
        self.assertEqual(self.fit["constant"].shape, ())
        self.assertEqual(self.fit["constant"], success.sum() / n.sum())
        trust = ((1 + success) / (2 + n)).clip(min=0.5)
        eq(self.fit["trust"], trust)
        eq(self.fit["level"], [round(8 * float(x)) for x in trust])
        for k, dtype in (
            ("n", np.int64),
            ("success", np.int64),
            ("trust", np.float64),
            ("level", np.int8),
        ):
            self.assertEqual(self.fit[k].dtype, dtype)
            self.assertEqual(self.fit[k].shape, (96,))

    def test_fresh_histories_and_probe_budget(self):
        history = m.previous.read(9356)
        for key in ("packed", "episodes"):
            fresh = {x.tobytes() for x in self.bank[key]}
            self.assertEqual(len(fresh), 128)
            self.assertTrue(fresh.isdisjoint(x.tobytes() for x in history[key]))
        rng = np.random.default_rng(936201)
        eq(self.live["runOrder"], np.stack([rng.permutation(72) for _ in range(128)]))
        eq(self.live["damage"], np.random.default_rng(936202).integers(8, size=128))
        eq(self.live["random"], np.random.default_rng(936203).integers(7, size=128))
        first, last = self.live["first"], self.live["last"]
        eq(np.count_nonzero(first, axis=-1), 7)
        repeated = np.take_along_axis(first, last, axis=-1) != 0
        eq(np.count_nonzero(self.live["probe"], axis=-1), 8 - repeated.astype(int))
        eq(last[:, :, 1], last[:, :, 2])
        eq(first[:, :, 1], first[:, :, 2])

    def test_observations_alone_reproduce_choices_and_cells(self):
        for key in ("sign", "cell", "level"):
            self.assertEqual(self.score[key].shape, (128, 6, 5, 32))
            self.assertEqual(self.score[key].dtype, np.int8)
        fields = {k: self.live[k] for k in ("first", "probe", "last", "group")}
        bank = {"totals": self.bank["totals"]}
        with (
            patch.object(m, "read", side_effect=AssertionError("private lookup")),
            patch.object(
                m.previous, "read", side_effect=AssertionError("training lookup")
            ),
        ):
            sign, cell = _apply(bank, fields)
            shuffled = {
                k: v[:, ::-1, ::-1] if k != "group" else v for k, v in fields.items()
            }
            inverse_sign, inverse_cell = _apply(bank, shuffled)
        eq(inverse_sign, sign[:, ::-1, ::-1])
        eq(inverse_cell, cell[:, ::-1, ::-1])
        eq(sign, self.live["sign"][..., 2, :])
        eq(sign, self.score["sign"][:, :, :3])
        eq(cell, self.score["cell"][:, :, :3])
        self.assertTrue(((0 <= self.score["cell"]) & (self.score["cell"] < 96)).all())
        eq(self.score["level"], self.fit["level"][self.score["cell"]])

    def test_correct_only_wrong_observed_final_answers_then_undo(self):
        transient = self.live["probe"][:, :, 1:2, 2]
        truth = self.bank["truth"][:, :, None]
        corrected = np.where(transient != 0, truth, 0)
        changed = np.count_nonzero(corrected != transient, axis=-1)
        self.assertTrue((changed <= 1).all())
        self.assertTrue((changed == 1).any())
        self.assertTrue((changed == 0).any())
        sign, cell = m.apply(
            self.bank["totals"],
            self.live["first"][:, :, 1:2],
            corrected,
            self.live["last"][:, :, 1:2, 2],
            self.live["group"],
        )
        eq(sign, self.score["sign"][:, :, 3:4])
        eq(cell, self.score["cell"][:, :, 3:4])
        for key in ("sign", "cell", "level", "brier"):
            eq(self.score[key][:, :, 4], self.score[key][:, :, 1])

    def test_brier_uses_same_choices_for_every_confidence_method(self):
        brier = self.score["brier"]
        self.assertEqual(brier.shape, (128, 6, 5, 4))
        self.assertEqual(brier.dtype, np.float64)
        correct = self.score["sign"] == self.bank["truth"][:, :, None]
        probabilities = (
            1.0,
            self.fit["constant"],
            self.score["level"] / 8,
            self.fit["trust"][self.score["cell"]],
        )
        for j, probability in enumerate(probabilities):
            loss = np.where(correct, (1 - probability) ** 2, probability**2)
            close(brier[..., j], loss.mean(axis=-1), rtol=0, atol=1e-14)
        self.assertTrue(m.read(9364)["reproduced"])

    def test_primary_calibration_bins_and_paired_adoption_exclude_corrections(self):
        level = self.score["level"][:, :, :3]
        correct = self.score["sign"][:, :, :3] == self.bank["truth"][:, :, None]
        eq(self.score["count"], [(level == k).sum() for k in range(4, 9)])
        eq(self.score["success"], [(level[correct] == k).sum() for k in range(4, 9)])
        loss = self.score["brier"][:, :, :3]
        delta = loss[..., [0, 1, 3]] - loss[..., 2:3]
        paired = delta.mean(axis=(1, 2))
        gain = paired.mean(axis=0)
        samples = np.random.default_rng(936301).integers(128, size=(4096, 128))
        ci = np.percentile(paired[samples].mean(axis=1), [2.5, 97.5], axis=0).T
        close(self.score["gain"], gain, rtol=0, atol=1e-14)
        close(self.score["ci"], ci, rtol=0, atol=1e-14)
        self.assertTrue(self.score["restored"])
        adopt = (
            (gain[:2] >= 0.005).all()
            and (ci[:2, 0] > 0).all()
            and (delta[..., 1].mean(axis=(0, 2)) >= -0.01).all()
        )
        eq(self.score["adopt"], adopt)
