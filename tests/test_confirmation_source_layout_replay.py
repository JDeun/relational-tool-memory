"""Synthetic feature paths for the unequal-segment recurrent catalog."""

import unittest
from itertools import product

import numpy as np
import rtm_carry_online_budget_confirmation_source_layout_replay as m
import rtm_carry_online_budget_confirmation_source_recurrent as old
import torch


class Fake:
    def __init__(self):
        self.rows = 0

    def features(self, z, kind):
        self.rows += len(z)
        a, b = z.unbind(-1)
        return torch.cat((a * b, a - b if kind == "preMLP" else a + b), dim=1)


class LayoutReplay(unittest.TestCase):
    def setUp(self):
        self.p = old.init(0)
        self.rows = m.grid()

    @torch.no_grad()
    def independent(self, rows, kind="hidden", skip_middle=False):
        state = old.start(len(rows))
        for j, size in enumerate((32, 8, 8)):
            if j == 1 and skip_middle:
                continue
            x = old.features(torch.full((len(rows),), size), rows[:, j], j)
            state, _ = old.advance(Fake(), self.p, kind, state, x)
        return state, old.read(state, self.p)

    def test_grid_and_independent_uncompressed_forecasts(self):
        expected = torch.tensor(list(product(range(33), range(9), range(9))))
        self.assertEqual(self.rows.dtype, torch.long)
        torch.testing.assert_close(self.rows, expected)
        for kind in old.NAMES:
            live = Fake()
            actual = m.catalog(live, self.p, kind, self.rows)
            baseline = self.independent(expected, kind)
            torch.testing.assert_close(actual, baseline, atol=1e-13, rtol=0)
            if kind in ("hidden", "preMLP"):
                self.assertEqual(live.rows, 33 + 33 * 9 + 33 * 9 * 9)
            if kind == "reset":
                self.assertEqual(live.rows, 9)
                torch.testing.assert_close(
                    actual[0][:9], actual[0][-9:], rtol=0, atol=0
                )

    def test_corrupt_retract_and_restore_use_the_original_ids(self):
        clean = m.catalog(Fake(), self.p, "hidden", self.rows)
        report, raw, z = m.audit(Fake(), self.p, self.rows, *clean)
        self.assertLess(max(report["errors"].values()), 1e-8)
        self.assertGreater(report["changed"], 1e-10)
        self.assertEqual(z.shape, (2, 8, 2))
        subset = self.rows[raw["ids"]]
        self.assertEqual(subset.shape, (32, 3))
        damaged = subset.clone()
        damaged[:, 1] = 8 - damaged[:, 1]
        for key, rows in (
            ("corrupt", damaged),
            ("retract", subset),
            ("restore", subset),
        ):
            state, p = self.independent(rows, skip_middle=key == "retract")
            np.testing.assert_allclose(
                raw[key + "States"][-1], state.numpy(), rtol=0, atol=1e-13
            )
            np.testing.assert_allclose(raw[key], p.numpy(), rtol=0, atol=1e-13)
        np.testing.assert_array_equal(raw["retractStates"][0], raw["retractStates"][1])
        np.testing.assert_array_equal(raw["clean"], raw["restore"])
        matched = subset.clone()
        matched[:, 1] = 0
        self.assertGreater(
            abs(self.independent(matched)[1].numpy() - raw["retract"]).max(), 1e-8
        )

    def test_uniform_segments_reproduce_original_code(self):
        lengths = (16, 16, 16)
        rows = m.grid(lengths)
        expected = old.catalog(Fake(), self.p, "hidden", rows)
        actual = m.catalog(Fake(), self.p, "hidden", rows, lengths)
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
        a, ar, az = old.audit(Fake(), self.p, rows, *expected)
        b, br, bz = m.audit(Fake(), self.p, rows, *actual, lengths=lengths)
        self.assertEqual(a, b)
        self.assertEqual(ar.keys(), br.keys())
        for key in ar:
            np.testing.assert_array_equal(ar[key], br[key])
        torch.testing.assert_close(az, bz, rtol=0, atol=0)

    def test_reject_misalignment_and_audit_failures(self):
        for lengths in ((32, 8), (32, 0, 8), (32, 8.5, 8)):
            with self.assertRaises(ValueError):
                m.grid(lengths)
        for rows in (self.rows[:-1], self.rows.flip(0), self.rows.double()):
            with self.assertRaises(ValueError):
                m.catalog(Fake(), self.p, "hidden", rows)
        s, p = m.catalog(Fake(), self.p, "hidden", self.rows)
        p[0, 0] += 1e-6
        with self.assertRaises(ArithmeticError):
            m.audit(Fake(), self.p, self.rows, s, p)
        zero = [torch.zeros_like(v) for v in self.p]
        unchanged = m.catalog(Fake(), zero, "hidden", self.rows)
        with self.assertRaises(ArithmeticError):
            m.audit(Fake(), zero, self.rows, *unchanged)
